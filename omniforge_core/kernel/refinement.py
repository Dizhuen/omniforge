"""Reference-Anchored A/B refinement loop with automatic snapshot rollback on QA or VLM regression."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..qa.contact_sheet import build_ab_comparison_sheet
from ..qa.render_inspect import RenderInspectResult, render_inspect
from ..qa.vlm_critic import VLMCriticFn, VLMCritiqueVerdict, compute_images_sha256
from .runner import ForgeRunner, StepExecutionReport, StepSpec


@dataclass(frozen=True)
class ABRefinementResult:
    """Structured outcome of a single Reference-Anchored A/B refinement step."""

    step_id: str
    ok: bool
    reverted: bool
    reason: str
    before_snapshot_id: str
    before_image_path: Path
    after_image_path: Path | None = None
    ab_sheet_path: Path | None = None
    ab_sheet_sha256: str | None = None
    reference_image_path: Path | None = None
    step_report: StepExecutionReport | None = None
    vlm_verdict: VLMCritiqueVerdict | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "ok": self.ok,
            "reverted": self.reverted,
            "reason": self.reason,
            "before_snapshot_id": self.before_snapshot_id,
            "before_image_path": str(self.before_image_path),
            "after_image_path": str(self.after_image_path) if self.after_image_path else None,
            "ab_sheet_path": str(self.ab_sheet_path) if self.ab_sheet_path else None,
            "ab_sheet_sha256": self.ab_sheet_sha256,
            "reference_image_path": str(self.reference_image_path) if self.reference_image_path else None,
            "vlm_verdict": (
                {
                    "passed": self.vlm_verdict.passed,
                    "severity": self.vlm_verdict.severity,
                    "summary": self.vlm_verdict.summary,
                    "score": self.vlm_verdict.score,
                    "ab_winner": self.vlm_verdict.ab_winner,
                    "reference_image_sha256": self.vlm_verdict.reference_image_sha256,
                }
                if self.vlm_verdict is not None
                else None
            ),
        }


def _pick_representative_image(res: RenderInspectResult) -> Path:
    if res.contact_sheet_path is not None and res.contact_sheet_path.is_file():
        return res.contact_sheet_path
    if not res.image_paths:
        raise RuntimeError(f"render_inspect(mode={res.mode!r}) produced zero images")
    return res.image_paths[0]


def run_ab_refinement_step(
    step: StepSpec,
    *,
    runner: ForgeRunner,
    vlm_critic: VLMCriticFn,
    inspect_mode: str = "clay_4view",
    render_engine: str = "BLENDER_WORKBENCH",
    render_resolution: tuple[int, int] = (256, 256),
    render_samples: int = 16,
    reference_png: str | Path | None = None,
    min_score: float | None = None,
    focus_objects: Sequence[str] | None = None,
    focus_points: Sequence[tuple[float, float, float]] | None = None,
    bpy_mod=None,
) -> ABRefinementResult:
    """Run a single guarded A/B refinement edit step and auto-rollback on QA failure or visual regression.

    Workflow:
    1. Snapshot active scene (``before_snap``) and render ``before_png`` in ``inspect_mode``.
    2. Execute ``step`` via ``ForgeRunner`` (enforcing ``target_refs`` Scoped Object Diff + geometric QA).
    3. Render ``after_png`` in the exact same view and stitch ``ab_sheet.png`` (optionally anchored to ``reference_png``).
    4. Evaluate ``vlm_critic`` on ``ab_sheet.png`` (bound to its SHA-256).
    5. Auto-rollback to ``before_snap`` if step failed QA/ScopedDiff, OR ``verdict.passed is False``,
       OR ``verdict.ab_winner == "before"``, OR ``min_score`` is set and not met.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    ref_path = Path(reference_png).resolve() if reference_png is not None else None
    if ref_path is not None and not ref_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_path}")

    ab_root = runner.forge_dir / "exports" / f"ab_{step.step_id}"
    before_dir = ab_root / "before"
    after_dir = ab_root / "after"

    # 1. Pre-edit snapshot and BEFORE render
    before_snap = runner.snapshots.create_snapshot(label=f"ab_before_{step.step_id}", bpy_mod=bpy_mod)
    before_inspect = render_inspect(
        before_dir,
        mode=inspect_mode,
        engine=render_engine,
        resolution=render_resolution,
        samples=render_samples,
        save_contact_sheet=True,
        focus_objects=focus_objects,
        focus_points=focus_points,
        bpy_mod=bpy_mod,
    )
    before_png = _pick_representative_image(before_inspect)

    # 2. Execute scoped edit step through ForgeRunner (Scoped Object Diff + geometry QA)
    reports = runner.run_dag(
        [step],
        bpy_mod=bpy_mod,
        create_pre_snapshot=False,
        emit_approval_gate=False,
    )
    step_report = reports[0]
    if not step_report.ok:
        runner.snapshots.rollback(before_snap.snapshot_id, bpy_mod=bpy_mod)
        return ABRefinementResult(
            step_id=step.step_id,
            ok=False,
            reverted=True,
            reason=f"step_failed: {step_report.error}",
            before_snapshot_id=before_snap.snapshot_id,
            before_image_path=before_png,
            reference_image_path=ref_path,
            step_report=step_report,
        )

    # 3. Render AFTER view in identical framing and stitch A/B sheet
    after_inspect = render_inspect(
        after_dir,
        mode=inspect_mode,
        engine=render_engine,
        resolution=render_resolution,
        samples=render_samples,
        save_contact_sheet=True,
        focus_objects=focus_objects,
        focus_points=focus_points,
        bpy_mod=bpy_mod,
    )
    after_png = _pick_representative_image(after_inspect)

    ab_sheet_path = build_ab_comparison_sheet(
        before_png,
        after_png,
        ab_root / f"ab_sheet_{step.step_id}.png",
        reference_png=ref_path,
    )
    ab_sha = compute_images_sha256([ab_sheet_path])

    # Persist vlm_state.json for external orchestrators inspecting the A/B sheet
    vlm_state = {
        "step_id": step.step_id,
        "mode": f"ab_{inspect_mode}",
        "image_paths": [str(ab_sheet_path)],
        "image_sha256": ab_sha,
        "reference_image_path": str(ref_path) if ref_path else None,
        "updated_at": time.time(),
    }
    vlm_state_path = runner.forge_dir / "vlm_state.json"
    vlm_tmp = runner.forge_dir / ".vlm_state.json.tmp"
    vlm_tmp.write_text(json.dumps(vlm_state, indent=2, ensure_ascii=False), encoding="utf-8")
    vlm_tmp.replace(vlm_state_path)

    # 4. Run VLM critic on the stitched A/B sheet
    verdict = vlm_critic(
        step.step_id,
        [ab_sheet_path],
        step.task_goal or f"Reference-anchored A/B refinement check for {step.step_id}",
    )

    # 5. Strict rollback enforcement
    revert_reasons: list[str] = []
    if not verdict.passed:
        revert_reasons.append(f"vlm_rejected({verdict.severity}: {verdict.summary})")
    if verdict.ab_winner == "before":
        revert_reasons.append("ab_regression(winner=before)")
    if min_score is not None:
        if verdict.score is None:
            revert_reasons.append(f"missing_score(min_score={min_score})")
        elif float(verdict.score) < float(min_score):
            revert_reasons.append(f"score_below_threshold({verdict.score} < {min_score})")

    if revert_reasons:
        runner.snapshots.rollback(before_snap.snapshot_id, bpy_mod=bpy_mod)
        return ABRefinementResult(
            step_id=step.step_id,
            ok=False,
            reverted=True,
            reason="; ".join(revert_reasons),
            before_snapshot_id=before_snap.snapshot_id,
            before_image_path=before_png,
            after_image_path=after_png,
            ab_sheet_path=ab_sheet_path,
            ab_sheet_sha256=ab_sha,
            reference_image_path=ref_path,
            step_report=step_report,
            vlm_verdict=verdict,
        )

    return ABRefinementResult(
        step_id=step.step_id,
        ok=True,
        reverted=False,
        reason="accepted",
        before_snapshot_id=before_snap.snapshot_id,
        before_image_path=before_png,
        after_image_path=after_png,
        ab_sheet_path=ab_sheet_path,
        ab_sheet_sha256=ab_sha,
        reference_image_path=ref_path,
        step_report=step_report,
        vlm_verdict=verdict,
    )
