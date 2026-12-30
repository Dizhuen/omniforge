"""VLM visual critique protocol, OpenAI-compatible HTTP client, FileBackedVLMCritic,
basic pixel-level render sanity checker, and Approval Gate reports.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

VALID_VERDICT_SEVERITIES = frozenset({"ok", "warning", "critical"})
VALID_ISSUE_SEVERITIES = frozenset({"info", "warning", "critical"})
VALID_AB_WINNERS = frozenset({"after", "before", "tie"})

DEFAULT_VLM_CRITIQUE_PROMPT = (
    "Inspect the rendered views (orbit_4view / top_down / hero_shot) against the task specification. "
    "Report whether the scene matches the brief, and list any critical defects: floating objects, "
    "geometry clipping/interpenetration, inverted or broken proportions, or unexpected empty zones. "
    "Return JSON: {\"passed\": bool, \"severity\": \"ok\"|\"warning\"|\"critical\", "
    "\"summary\": str, \"issues\": [{\"category\": str, \"severity\": str, \"description\": str, "
    "\"suggested_fix\": str}]}."
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)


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
    score: float | None = None
    ab_winner: str | None = None
    reference_image_sha256: str | None = None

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


def parse_vlm_verdict_json(
    raw_text: str,
    image_paths: Sequence[Path] = (),
) -> VLMCritiqueVerdict:
    """Strictly parse a VLM JSON response (supporting optional ```json fences).

    Fail-closed: malformed JSON or schema violations return passed=False, severity='critical'.
    """
    cleaned = raw_text.strip()
    m = _CODE_FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return VLMCritiqueVerdict(
            passed=False,
            severity="critical",
            summary=f"VLM JSON parse error: {exc}",
            issues=(
                CritiqueIssue(
                    category="vlm_parse_error",
                    severity="critical",
                    description=f"Invalid JSON payload from VLM: {exc}",
                ),
            ),
            image_paths=tuple(str(p) for p in image_paths),
        )

    if not isinstance(data, dict):
        return VLMCritiqueVerdict(
            passed=False,
            severity="critical",
            summary="VLM response root must be a JSON object.",
            issues=(
                CritiqueIssue(
                    category="vlm_schema_error",
                    severity="critical",
                    description=f"Expected dict root, got {type(data).__name__}",
                ),
            ),
            image_paths=tuple(str(p) for p in image_paths),
        )

    passed = data.get("passed")
    severity = data.get("severity")
    summary = data.get("summary")
    raw_issues = data.get("issues", [])

    if (
        not isinstance(passed, bool)
        or severity not in VALID_VERDICT_SEVERITIES
        or not isinstance(summary, str)
        or not isinstance(raw_issues, list)
    ):
        return VLMCritiqueVerdict(
            passed=False,
            severity="critical",
            summary="VLM response failed schema validation.",
            issues=(
                CritiqueIssue(
                    category="vlm_schema_error",
                    severity="critical",
                    description="Required fields: passed(bool), severity(ok|warning|critical), summary(str), issues(list).",
                ),
            ),
            image_paths=tuple(str(p) for p in image_paths),
        )

    parsed_issues: list[CritiqueIssue] = []
    for idx, item in enumerate(raw_issues):
        if not isinstance(item, dict):
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary=f"VLM issue #{idx} is not an object.",
                issues=(
                    CritiqueIssue(
                        category="vlm_schema_error",
                        severity="critical",
                        description=f"Issue entry #{idx} must be a JSON object.",
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )
        cat = item.get("category")
        isev = item.get("severity")
        desc = item.get("description")
        fix = item.get("suggested_fix", "")
        if not isinstance(cat, str) or isev not in VALID_ISSUE_SEVERITIES or not isinstance(desc, str):
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary=f"VLM issue #{idx} failed schema validation.",
                issues=(
                    CritiqueIssue(
                        category="vlm_schema_error",
                        severity="critical",
                        description=f"Issue #{idx} requires category(str), severity(info|warning|critical), description(str).",
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )
        parsed_issues.append(
            CritiqueIssue(
                category=cat,
                severity=isev,
                description=desc,
                suggested_fix=str(fix) if fix is not None else "",
            )
        )

    raw_score = data.get("score")
    parsed_score: float | None = None
    if raw_score is not None:
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary="VLM score failed schema validation.",
                issues=(
                    CritiqueIssue(
                        category="vlm_schema_error",
                        severity="critical",
                        description=f"Field 'score' must be a number in [0.0, 10.0], got {raw_score!r}.",
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )
        parsed_score = float(raw_score)
        if not (0.0 <= parsed_score <= 10.0):
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary=f"VLM score out of range [0, 10]: {parsed_score}.",
                issues=(
                    CritiqueIssue(
                        category="vlm_schema_error",
                        severity="critical",
                        description=f"Field 'score' must be within [0.0, 10.0], got {parsed_score}.",
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )

    raw_winner = data.get("ab_winner")
    parsed_winner: str | None = None
    if raw_winner is not None:
        if not isinstance(raw_winner, str) or raw_winner not in VALID_AB_WINNERS:
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary=f"VLM ab_winner failed schema validation: {raw_winner!r}.",
                issues=(
                    CritiqueIssue(
                        category="vlm_schema_error",
                        severity="critical",
                        description=(
                            f"Field 'ab_winner' must be one of {sorted(VALID_AB_WINNERS)}, got {raw_winner!r}."
                        ),
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )
        parsed_winner = raw_winner

    raw_ref_sha = data.get("reference_image_sha256")
    parsed_ref_sha: str | None = None
    if raw_ref_sha is not None:
        if not isinstance(raw_ref_sha, str) or not raw_ref_sha.strip():
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary="VLM reference_image_sha256 failed schema validation.",
                issues=(
                    CritiqueIssue(
                        category="vlm_schema_error",
                        severity="critical",
                        description="Field 'reference_image_sha256' must be a non-empty string when provided.",
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )
        parsed_ref_sha = raw_ref_sha.strip().lower()

    return VLMCritiqueVerdict(
        passed=passed,
        severity=severity,
        summary=summary,
        issues=tuple(parsed_issues),
        image_paths=tuple(str(p) for p in image_paths),
        score=parsed_score,
        ab_winner=parsed_winner,
        reference_image_sha256=parsed_ref_sha,
    )


class OpenAICompatibleVLMCritic:
    """Real HTTP VLM critic using stdlib urllib.request against OpenAI-compatible Chat Completions."""

    def __init__(
        self,
        *,
        api_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_sec: float = 60.0,
    ):
        self.api_url = (api_url or os.environ.get("OMNIFORGE_VLM_API_URL", "")).strip()
        self.api_key = (api_key or os.environ.get("OMNIFORGE_VLM_API_KEY", "")).strip()
        self.model = (model or os.environ.get("OMNIFORGE_VLM_MODEL", "gpt-4o-mini")).strip()
        self.timeout_sec = float(timeout_sec)

    def build_request_payload(
        self,
        step_id: str,
        image_paths: Sequence[Path],
        task_goal: str = "",
    ) -> dict[str, Any]:
        prompt = build_vlm_critique_prompt(task_goal, step_id, [p.stem for p in image_paths])
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        return {
            "model": self.model,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": content}],
        }

    def __call__(
        self,
        step_id: str,
        image_paths: Sequence[Path],
        task_goal: str = "",
    ) -> VLMCritiqueVerdict:
        if not self.api_url:
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary="OMNIFORGE_VLM_API_URL is not configured.",
                issues=(
                    CritiqueIssue(
                        category="vlm_config_error",
                        severity="critical",
                        description="Cannot call OpenAICompatibleVLMCritic without api_url.",
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )

        payload = self.build_request_payload(step_id, image_paths, task_goal)
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "OmniForge-VLM-Critic/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                resp_body = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary=f"VLM HTTP request failed: {exc}",
                issues=(
                    CritiqueIssue(
                        category="vlm_network_error",
                        severity="critical",
                        description=str(exc),
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )

        try:
            outer = json.loads(resp_body)
            msg_content = outer["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary=f"Unexpected VLM API response envelope: {exc}",
                issues=(
                    CritiqueIssue(
                        category="vlm_envelope_error",
                        severity="critical",
                        description=str(exc),
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )

        return parse_vlm_verdict_json(str(msg_content), image_paths=image_paths)


def compute_images_sha256(image_paths: Sequence[Path]) -> str:
    """Compute a deterministic SHA-256 digest binding a VLM verdict to specific rendered image(s)."""
    existing = [Path(p).resolve() for p in image_paths if Path(p).is_file()]
    if not existing:
        return hashlib.sha256(b"").hexdigest()
    if len(existing) == 1:
        h = hashlib.sha256()
        h.update(existing[0].read_bytes())
        return h.hexdigest()
    parts: list[str] = []
    for p in sorted(existing, key=lambda x: x.name):
        ih = hashlib.sha256(p.read_bytes()).hexdigest()
        parts.append(f"{p.name}:{ih}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def write_vlm_verdict_file(
    verdict_dir_or_path: str | Path,
    *,
    step_id: str,
    verdict_json: str | dict[str, Any],
    image_sha256: str,
    expected_image_sha256: str | None = None,
) -> tuple[Path, VLMCritiqueVerdict]:
    """Validate a VLM verdict JSON via parse_vlm_verdict_json and atomically write it with image_sha256 binding.

    Rejects stale verdicts when ``expected_image_sha256`` is provided and does not match ``image_sha256``,
    and rejects malformed or schema-invalid verdicts.
    """
    sha_clean = str(image_sha256).strip().lower()
    if not sha_clean:
        raise ValueError("image_sha256 is required to bind a VLM verdict to the current render attempt")
    if expected_image_sha256 is not None:
        exp_clean = str(expected_image_sha256).strip().lower()
        if exp_clean and sha_clean != exp_clean:
            raise ValueError(
                f"Stale VLM verdict rejected: image_sha256={sha_clean!r} does not match "
                f"current attempt image_sha256={exp_clean!r}"
            )

    raw_text = json.dumps(verdict_json, ensure_ascii=False) if isinstance(verdict_json, dict) else str(verdict_json)
    parsed = parse_vlm_verdict_json(raw_text)
    if any(i.category in ("vlm_parse_error", "vlm_schema_error") for i in parsed.issues):
        raise ValueError(f"Invalid VLM verdict JSON: {parsed.summary}")

    payload: dict[str, Any] = {
        "step_id": step_id,
        "image_sha256": sha_clean,
        "submitted_at": time.time(),
        "passed": parsed.passed,
        "severity": parsed.severity,
        "summary": parsed.summary,
        "issues": [
            {
                "category": iss.category,
                "severity": iss.severity,
                "description": iss.description,
                "suggested_fix": iss.suggested_fix,
            }
            for iss in parsed.issues
        ],
    }
    if parsed.score is not None:
        payload["score"] = parsed.score
    if parsed.ab_winner is not None:
        payload["ab_winner"] = parsed.ab_winner
    if parsed.reference_image_sha256 is not None:
        payload["reference_image_sha256"] = parsed.reference_image_sha256

    dest = Path(verdict_dir_or_path).resolve()
    if dest.suffix.lower() == ".json":
        dest.parent.mkdir(parents=True, exist_ok=True)
        target = dest
    else:
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / f"{step_id}.json"

    tmp = target.parent / f".{target.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target, parsed


def _canonicalize_verdict_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def _hash_verdict_issues(issues: Sequence[CritiqueIssue]) -> str:
    norm = sorted(
        (
            {
                "category": _canonicalize_verdict_text(i.category),
                "severity": _canonicalize_verdict_text(i.severity),
                "description": _canonicalize_verdict_text(i.description),
                "suggested_fix": _canonicalize_verdict_text(i.suggested_fix),
            }
            for i in issues
        ),
        key=lambda d: (d["category"], d["severity"], d["description"], d["suggested_fix"]),
    )
    return hashlib.sha256(json.dumps(norm, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _hash_verdict_summary(summary: str) -> str:
    return hashlib.sha256(_canonicalize_verdict_text(summary).encode("utf-8")).hexdigest()


class FileBackedVLMCritic:
    """Adapter allowing an external orchestrator agent to supply a VLM verdict via JSON file,
    with fail-closed anti-recycled verdict ledger enforcement."""

    def __init__(
        self,
        verdict_path_or_dir: str | Path,
        *,
        require_image_sha256: bool = False,
        history_ledger_path: str | Path | None = None,
    ):
        self.path = Path(verdict_path_or_dir).resolve()
        self.require_image_sha256 = bool(require_image_sha256)
        if history_ledger_path is not None:
            self.history_ledger_path = Path(history_ledger_path).resolve()
        else:
            base_dir = self.path if (self.path.is_dir() or self.path.suffix.lower() != ".json") else self.path.parent
            self.history_ledger_path = (base_dir / ".vlm_verdict_history.jsonl").resolve()

    def _read_history_ledger(self) -> list[dict[str, Any]]:
        if not self.history_ledger_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for raw_line in self.history_ledger_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                entries.append(rec)
        return entries

    def _append_history_ledger_atomic(self, entry: dict[str, Any], existing_entries: list[dict[str, Any]]) -> None:
        self.history_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(e, sort_keys=True, ensure_ascii=False) for e in existing_entries]
        lines.append(json.dumps(entry, sort_keys=True, ensure_ascii=False))
        tmp = self.history_ledger_path.parent / f".{self.history_ledger_path.name}.tmp"
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(self.history_ledger_path)

    def __call__(
        self,
        step_id: str,
        image_paths: Sequence[Path],
        task_goal: str = "",
    ) -> VLMCritiqueVerdict:
        target = (self.path / f"{step_id}.json") if self.path.is_dir() else self.path
        if not target.is_file():
            return VLMCritiqueVerdict(
                passed=False,
                severity="critical",
                summary=f"VLM verdict file not found: {target}",
                issues=(
                    CritiqueIssue(
                        category="vlm_verdict_missing",
                        severity="critical",
                        description=f"Expected orchestrator verdict JSON at {target}",
                    ),
                ),
                image_paths=tuple(str(p) for p in image_paths),
            )
        raw_text = target.read_text(encoding="utf-8")
        try:
            raw_obj = json.loads(raw_text)
        except json.JSONDecodeError:
            return parse_vlm_verdict_json(raw_text, image_paths=image_paths)

        provided_sha = ""
        actual_sha = compute_images_sha256(image_paths)
        if isinstance(raw_obj, dict) and (self.require_image_sha256 or "image_sha256" in raw_obj):
            provided_sha = str(raw_obj.get("image_sha256", "")).strip().lower()
            indiv_shas = {
                hashlib.sha256(Path(p).read_bytes()).hexdigest()
                for p in image_paths
                if Path(p).is_file()
            }
            if not provided_sha or (provided_sha != actual_sha and provided_sha not in indiv_shas):
                return VLMCritiqueVerdict(
                    passed=False,
                    severity="critical",
                    summary=(
                        f"Stale VLM verdict rejected for {step_id}: "
                        f"verdict image_sha256={provided_sha!r} != current render {actual_sha!r}"
                    ),
                    issues=(
                        CritiqueIssue(
                            category="vlm_stale_verdict",
                            severity="critical",
                            description=(
                                f"Verdict image_sha256={provided_sha!r} does not match "
                                f"current render attempt {actual_sha!r}"
                            ),
                            suggested_fix="Inspect the newly rendered images and submit a fresh verdict with the current image_sha256.",
                        ),
                    ),
                    image_paths=tuple(str(p) for p in image_paths),
                )

        verdict = parse_vlm_verdict_json(raw_text, image_paths=image_paths)
        if any(i.category in ("vlm_parse_error", "vlm_schema_error") for i in verdict.issues):
            return verdict

        effective_sha = provided_sha or actual_sha
        has_issues = len(verdict.issues) > 0
        issues_hash = _hash_verdict_issues(verdict.issues)
        summary_hash = _hash_verdict_summary(verdict.summary)
        summary_norm = _canonicalize_verdict_text(verdict.summary)

        history = self._read_history_ledger()
        same_sha_already_recorded = False
        for prev in history:
            prev_sha = str(prev.get("image_sha256", "")).strip().lower()
            if not prev_sha:
                continue
            if prev_sha == effective_sha:
                same_sha_already_recorded = True
                continue
            if has_issues:
                if bool(prev.get("has_issues", False)) and prev.get("issues_hash") == issues_hash:
                    return VLMCritiqueVerdict(
                        passed=False,
                        severity="critical",
                        summary=(
                            f"RECYCLED_VERDICT_DETECTED for {step_id}: issues list matches previous verdict "
                            f"from different render image_sha256={prev_sha}"
                        ),
                        issues=(
                            CritiqueIssue(
                                category="RECYCLED_VERDICT_DETECTED",
                                severity="critical",
                                description=(
                                    f"Recycled verdict issues detected (current image_sha256={effective_sha}, "
                                    f"conflicting image_sha256={prev_sha})."
                                ),
                                suggested_fix="Visually inspect the new render and author a fresh verdict describing the current image.",
                            ),
                        ),
                        image_paths=tuple(str(p) for p in image_paths),
                    )
            else:
                if summary_norm and prev.get("summary_hash") == summary_hash:
                    return VLMCritiqueVerdict(
                        passed=False,
                        severity="critical",
                        summary=(
                            f"RECYCLED_VERDICT_DETECTED for {step_id}: summary verbatim-matches previous verdict "
                            f"from different render image_sha256={prev_sha}"
                        ),
                        issues=(
                            CritiqueIssue(
                                category="RECYCLED_VERDICT_DETECTED",
                                severity="critical",
                                description=(
                                    f"Recycled verdict summary detected (current image_sha256={effective_sha}, "
                                    f"conflicting image_sha256={prev_sha})."
                                ),
                                suggested_fix="Visually inspect the new render and author a unique verdict summary for the current image.",
                            ),
                        ),
                        image_paths=tuple(str(p) for p in image_paths),
                    )

        if not same_sha_already_recorded:
            self._append_history_ledger_atomic(
                {
                    "step_id": step_id,
                    "image_sha256": effective_sha,
                    "has_issues": has_issues,
                    "issues_hash": issues_hash,
                    "summary_hash": summary_hash,
                    "recorded_at": time.time(),
                },
                history,
            )

        return verdict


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

        if flt == 1:
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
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
    """Basic pixel-level render sanity check (non-empty, non-monochrome frames).

    Does NOT perform 3D semantic or geometric understanding; use OpenAICompatibleVLMCritic
    or FileBackedVLMCritic for multimodal critique, and checks.py (SpatialQAConfig) for
    3D overlap/grounding/material verification.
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
            f"All {len(image_paths)} rendered view(s) passed pixel-level render sanity checks."
            if passed
            else f"Detected {critical_count} blank/missing render frame(s) in {step_id}."
        ),
        issues=tuple(issues),
        image_paths=tuple(str(p) for p in image_paths),
        metrics={"views": per_view_stats},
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
