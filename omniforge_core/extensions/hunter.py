"""Blender Extensions API v1 search, compatibility filtering, and fail-closed SHA-256 quarantine downloader."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_EXTENSIONS_API_URL = "https://extensions.blender.org/api/v1/extensions/"
_USER_AGENT = "OmniForge-ExtensionHunter/1.0 (Blender 5.3.1)"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9._-]+")


class ExtensionIntegrityError(ValueError):
    """Raised when a downloaded extension archive fails strict SHA-256 verification."""


def _parse_version_tuple(version_str: str | None) -> tuple[int, int, int] | None:
    if not version_str:
        return None
    parts = [p.strip() for p in str(version_str).strip().split(".") if p.strip() != ""]
    if not parts:
        return None
    nums: list[int] = []
    for p in parts[:3]:
        m = re.match(r"^(\d+)", p)
        if not m:
            return None
        nums.append(int(m.group(1)))
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _is_version_compatible(
    target_version: str,
    version_min: str | None,
    version_max: str | None,
) -> bool:
    target = _parse_version_tuple(target_version)
    if target is None:
        raise ValueError(f"Invalid target blender_version: {target_version!r}")
    vmin = _parse_version_tuple(version_min)
    if vmin is not None and target < vmin:
        return False
    vmax = _parse_version_tuple(version_max)
    if vmax is not None and target >= vmax:
        return False
    return True


def _normalize_sha256(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip().lower()
    if s.startswith("sha256:"):
        s = s[len("sha256:") :].strip()
    return s


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ExtensionCandidate:
    """Metadata and archive digest for a candidate Blender Extension."""

    ext_id: str
    name: str
    tagline: str
    version: str
    ext_type: str
    blender_version_min: str
    blender_version_max: str | None
    archive_url: str
    archive_sha256: str
    archive_size: int = 0
    tags: tuple[str, ...] = ()
    website: str = ""
    relevance_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ext_id": self.ext_id,
            "name": self.name,
            "tagline": self.tagline,
            "version": self.version,
            "ext_type": self.ext_type,
            "blender_version_min": self.blender_version_min,
            "blender_version_max": self.blender_version_max,
            "archive_url": self.archive_url,
            "archive_sha256": self.archive_sha256,
            "archive_size": int(self.archive_size),
            "tags": list(self.tags),
            "website": self.website,
            "relevance_score": round(float(self.relevance_score), 4),
        }


def _score_candidate(query_tokens: list[str], item: dict[str, Any]) -> float:
    if not query_tokens:
        return 1.0
    ext_id = str(item.get("id") or item.get("ext_id") or "").lower()
    name = str(item.get("name") or "").lower()
    tagline = str(item.get("tagline") or "").lower()
    tags_list = item.get("tags") or []
    tags_text = " ".join(str(t).lower() for t in tags_list if isinstance(t, str))

    score = 0.0
    for tok in query_tokens:
        if tok == ext_id or tok == name:
            score += 5.0
        elif tok in ext_id:
            score += 3.5
        if tok in name:
            score += 3.0
        if tok in tags_text:
            score += 2.0
        if tok in tagline:
            score += 1.0
    return score


class ExtensionHunter:
    """Offline-testable client for Blender Extensions API v1 with strict SHA-256 quarantine caching."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        api_base_url: str = DEFAULT_EXTENSIONS_API_URL,
        timeout_sec: float = 30.0,
    ) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.quarantine_dir = self.cache_dir / "quarantine"
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.api_base_url = str(api_base_url)
        self.timeout_sec = float(timeout_sec)

    def _fetch_json(self, url: str) -> Any:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": _USER_AGENT,
                "Accept": "application/json",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw)

    def search(
        self,
        query: str,
        *,
        ext_type: str = "add-on",
        blender_version: str = "5.3.1",
        limit: int = 10,
    ) -> list[ExtensionCandidate]:
        """Search extensions index, filter by ext_type and Blender version bounds, and rank by relevance."""
        if int(limit) <= 0:
            return []

        payload = self._fetch_json(self.api_base_url)
        if isinstance(payload, dict):
            entries = payload.get("data")
            if entries is None:
                entries = payload.get("extensions", [])
        elif isinstance(payload, list):
            entries = payload
        else:
            raise ValueError("Unexpected Blender Extensions API payload type")

        if not isinstance(entries, list):
            raise ValueError("Blender Extensions API 'data' field must be a list")

        query_tokens = [tok for tok in re.split(r"[\s,/_-]+", str(query).strip().lower()) if tok]
        results: list[ExtensionCandidate] = []

        for raw in entries:
            if not isinstance(raw, dict):
                continue
            item_type = str(raw.get("type") or raw.get("ext_type") or "").strip().lower()
            if ext_type and item_type != str(ext_type).strip().lower():
                continue

            vmin = str(raw.get("blender_version_min") or "0.0.0").strip()
            vmax_raw = raw.get("blender_version_max")
            vmax = str(vmax_raw).strip() if vmax_raw else None
            if not _is_version_compatible(blender_version, vmin, vmax):
                continue

            score = _score_candidate(query_tokens, raw)
            if query_tokens and score <= 0.0:
                continue

            ext_id = str(raw.get("id") or raw.get("ext_id") or "").strip()
            name = str(raw.get("name") or ext_id).strip()
            version = str(raw.get("version") or "0.0.0").strip()
            archive_url = str(raw.get("archive_url") or "").strip()
            archive_hash = _normalize_sha256(
                raw.get("archive_hash") or raw.get("archive_sha256") or raw.get("sha256")
            )
            if not ext_id or not archive_url:
                continue

            tags_raw = raw.get("tags") or []
            tags = tuple(str(t) for t in tags_raw if isinstance(t, str))

            results.append(
                ExtensionCandidate(
                    ext_id=ext_id,
                    name=name,
                    tagline=str(raw.get("tagline") or "").strip(),
                    version=version,
                    ext_type=item_type or str(ext_type),
                    blender_version_min=vmin,
                    blender_version_max=vmax,
                    archive_url=archive_url,
                    archive_sha256=archive_hash,
                    archive_size=int(raw.get("archive_size") or 0),
                    tags=tags,
                    website=str(raw.get("website") or "").strip(),
                    relevance_score=score,
                )
            )

        results.sort(key=lambda c: (-c.relevance_score, c.ext_id, c.version))
        return results[: int(limit)]

    def quarantine_path_for(self, candidate: ExtensionCandidate) -> Path:
        safe_id = _SAFE_TOKEN_RE.sub("_", candidate.ext_id).strip("._") or "extension"
        safe_ver = _SAFE_TOKEN_RE.sub("_", candidate.version).strip("._") or "0.0.0"
        return self.quarantine_dir / f"{safe_id}-{safe_ver}.zip"

    def download_to_quarantine(self, candidate: ExtensionCandidate) -> Path:
        """Download candidate archive atomically into quarantine with fail-closed SHA-256 verification.

        If the archive is already present in quarantine and matches candidate.archive_sha256,
        returns immediately with zero HTTP requests.
        """
        expected_sha = _normalize_sha256(candidate.archive_sha256)
        if not _SHA256_RE.match(expected_sha):
            raise ExtensionIntegrityError(
                f"Candidate '{candidate.ext_id}' is missing a valid 64-hex SHA-256 digest: "
                f"{candidate.archive_sha256!r}"
            )

        dest = self.quarantine_path_for(candidate)
        if dest.is_file():
            existing_sha = _sha256_file(dest)
            if existing_sha == expected_sha:
                return dest
            # Corrupted or stale cached file: remove before re-downloading
            dest.unlink()

        if not candidate.archive_url:
            raise ValueError(f"Candidate '{candidate.ext_id}' has empty archive_url")

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp"
        req = urllib.request.Request(
            candidate.archive_url,
            headers={"User-Agent": _USER_AGENT},
            method="GET",
        )
        h = hashlib.sha256()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp, tmp_path.open("wb") as out_fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
                    out_fh.write(chunk)

            actual_sha = h.hexdigest()
            if actual_sha != expected_sha:
                raise ExtensionIntegrityError(
                    f"SHA-256 mismatch for extension '{candidate.ext_id}' ({candidate.archive_url}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )
            os.replace(tmp_path, dest)
            return dest
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
