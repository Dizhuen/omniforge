"""VLM visual critique protocol, local render sanity heuristics, and Approval Gate reports."""

from __future__ import annotations

import json
import struct
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_VLM_CRITIQUE_PROMPT = (
    "Inspect the rendered views (orbit_4view / top_down / hero_shot) against the task specification. "
    "Report whether the scene matches the brief, and list any critical defects: floating objects, "
    "geometry clipping/interpenetration, inverted or broken proportions, or unexpected empty zones. "
    "Return JSON: {\"passed\": bool, \"severity\": \"ok\"|\"warning\"|\"critical\", "
    "\"summary\": str, \"issues\": [{\"category\": str, \"severity\": str, \"description\": str, "
    "\"suggested_fix\": str}]}."
)


@dataclass(frozen=True)
class CritiqueIssue:
    category: str
    severity: str  # "info" | "warning" | "critical"
    description: str
    suggested_fix: str = ""


@dataclass(frozen=True)
class VLMCritiqueVerdict:
    passed: bool
    severity: str  # "ok" | "warning" | "critical"
    summary: str
    issues: tuple[CritiqueIssue, ...] = ()
    image_paths: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_feedback_text(self) -> str:
        lines = [f"VLM Verdict: passed={self.passed}, severity={self.severity}", f"Summary: {self.summary}"]
        for iss in self.issues:
            fix = f" | fix: {iss.suggested_fix}" if iss.suggested_fix else ""
            lines.append(f"- [{iss.severity}] {iss.category}: {iss.description}{fix}")
        return "\n".join(lines)


VLMCriticFn = Callable[[str, Sequence[Path], str], VLMCritiqueVerdict]


def build_vlm_critique_prompt(task_goal: str, step_id: str, view_names: Sequence[str]) -> str:
    views_str = ", ".join(view_names) if view_names else "hero"
    return (
        f"Step: {step_id}\n"
        f"Goal: {task_goal}\n"
        f"Views provided: {views_str}\n\n"
        f"{DEFAULT_VLM_CRITIQUE_PROMPT}"
    )


def _decode_png_stats(path: Path) -> dict[str, float]:
    """Decode basic PNG dimensions and luminance variance without external dependencies."""
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {path}")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []

    while pos < len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", data[:10])
        elif ctype == b"IDAT":
            idat_chunks.append(data)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0 or bit_depth != 8 or color_type not in (2, 6):
        return {"width": float(width), "height": float(height), "luma_std": 1.0, "mean_luma": 0.5}

    channels = 3 if color_type == 2 else 4
    stride = width * channels
    decompressed = zlib.decompress(b"".join(idat_chunks))

    # Reconstruct scanlines (PNG filters 0..4)
    prev = bytearray(stride)
    samples: list[float] = []
    step_y = max(1, height // 32)
    step_x = max(1, width // 32)
    offset = 0

    for y in range(height):
        flt = decompressed[offset]
        offset += 1
        row = bytearray(decompressed[offset : offset + stride])
        offset += stride

        if flt == 1:  # Sub
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 0xFF
        elif flt == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:  # Average
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif flt == 4:  # Paeth
            for i in range(stride):
                a = row[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF

        if y % step_y == 0:
            for x in range(0, width, step_x):
                idx = x * channels
                r, g, b = row[idx], row[idx + 1], row[idx + 2]
                samples.append((0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0)
        prev = row

    if not samples:
        return {"width": float(width), "height": float(height), "luma_std": 0.0, "mean_luma": 0.0}

    mean = sum(samples) / len(samples)
    var = sum((s - mean) ** 2 for s in samples) / len(samples)
    return {
        "width": float(width),
        "height": float(height),
        "mean_luma": round(mean, 4),
        "luma_std": round(var ** 0.5, 4),
    }


def heuristic_visual_critic(
    step_id: str,
    image_paths: Sequence[Path],
    task_goal: str = "",
) -> VLMCritiqueVerdict:
    """Offline visual sanity critic checking blank/monochrome/missing inspection renders.

    Used as a deterministic baseline or CI critic when no remote VLM API key is configured.
    """
    issues: list[CritiqueIssue] = []
    per_view_stats: dict[str, dict[str, float]] = {}

    if not image_paths:
        return VLMCritiqueVerdict(
            passed=False,
            severity="critical",
            summary="No rendered inspection images were produced.",
            issues=(
                CritiqueIssue(
                    category="missing_render",
                    severity="critical",
                    description="render_inspect produced zero images",
                    suggested_fix="Ensure target collection contains render_primary geometry.",
                ),
            ),
        )

    for p in image_paths:
        if not p.is_file() or p.stat().st_size == 0:
            issues.append(
                CritiqueIssue(
                    category="empty_file",
                    severity="critical",
                    description=f"Render file missing or empty: {p.name}",
                    suggested_fix="Re-run render_inspect with valid camera framing.",
                )
            )
            continue

        stats = _decode_png_stats(p)
        per_view_stats[p.name] = stats
        if stats["luma_std"] < 0.005:
            issues.append(
                CritiqueIssue(
                    category="blank_or_flat_frame",
                    severity="critical",
                    description=f"View {p.name} appears completely flat/blank (luma_std={stats['luma_std']})",
                    suggested_fix="Check object visibility, lighting energy, and camera framing.",
                )
            )

    critical_count = sum(1 for i in issues if i.severity == "critical")
    passed = critical_count == 0
    return VLMCritiqueVerdict(
        passed=passed,
        severity="ok" if passed else "critical",
        summary=(
            f"All {len(image_paths)} rendered view(s) passed visual sanity checks."
            if passed
            else f"Detected {critical_count} critical visual defect(s) in {step_id}."
        ),
        issues=tuple(issues),
        image_paths=tuple(str(p) for p in image_paths),
        metrics={"views": per_view_stats, "prompt_preview": build_vlm_critique_prompt(task_goal, step_id, [p.stem for p in image_paths])[:200]},
    )


def write_approval_gate(
    forge_dir: str | Path,
    *,
    stage_name: str,
    step_summaries: list[dict[str, Any]],
    contact_sheet_path: Path | None = None,
) -> Path:
    """Write a single stage-level Approval Gate manifest to .forge/approval_gate.json."""
    fdir = Path(forge_dir).resolve()
    fdir.mkdir(parents=True, exist_ok=True)
    gate_path = fdir / "approval_gate.json"

    all_passed = all(bool(s.get("ok")) for s in step_summaries)
    payload = {
        "schema_version": "1.0",
        "stage_name": stage_name,
        "generated_at": time.time(),
        "status": "READY_FOR_APPROVAL" if all_passed else "NEEDS_USER_INTERVENTION",
        "contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
        "steps": step_summaries,
    }
    tmp = fdir / ".approval_gate.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(gate_path)
    return gate_path
