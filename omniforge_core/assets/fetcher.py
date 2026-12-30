"""Offline-testable CC0 Poly Haven asset fetcher with strict 1k/2k VM guard and SHA-256 cache."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from ..sandbox.worker import compute_sha256

ALLOWED_RESOLUTIONS = frozenset({"1k", "2k"})

_TEXTURE_MAP_ALIASES: dict[str, tuple[str, ...]] = {
    "diffuse": ("Diffuse", "diff", "col", "albedo"),
    "roughness": ("Roughness", "rough"),
    "normal": ("nor_gl", "Normal", "nor_dx"),
    "nor_gl": ("nor_gl", "Normal"),
    "nor_dx": ("nor_dx", "Normal"),
    "displacement": ("Displacement", "disp"),
    "ao": ("AO", "ao"),
    "arm": ("arm", "ARM"),
    "metal": ("Metal", "metal"),
}


def _validate_resolution(resolution: str) -> str:
    res = str(resolution).strip().lower()
    if res not in ALLOWED_RESOLUTIONS:
        raise ValueError(
            f"Unsupported asset resolution {resolution!r}: VM OOM guard allows only "
            f"{sorted(ALLOWED_RESOLUTIONS)}."
        )
    return res


def _safe_relpath(rel: str) -> Path:
    """Prevent path traversal when saving relative include paths from API JSON."""
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe relative asset path: {rel!r}")
    return p


def verify_sources_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Verify every recorded asset file in sources_manifest.json for existence, size, and SHA-256."""
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        return {"ok": False, "verified_count": 0, "errors": [f"Manifest not found: {mpath}"]}

    raw = json.loads(mpath.read_text(encoding="utf-8"))
    entries = raw.get("entries", [])
    if not isinstance(entries, list):
        return {"ok": False, "verified_count": 0, "errors": ["Manifest 'entries' must be a list"]}

    errors: list[str] = []
    verified = 0
    required_fields = ("url", "source", "license", "path", "size_bytes", "sha256")

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"Entry #{idx} is not an object")
            continue
        missing = [k for k in required_fields if k not in entry]
        if missing:
            errors.append(f"Entry #{idx} missing required fields: {missing}")
            continue
        fpath = Path(entry["path"])
        if not fpath.is_file():
            errors.append(f"Missing asset file: {fpath}")
            continue
        actual_size = fpath.stat().st_size
        if actual_size != int(entry["size_bytes"]):
            errors.append(
                f"Size mismatch for {fpath.name}: expected {entry['size_bytes']}, got {actual_size}"
            )
            continue
        actual_sha = compute_sha256(fpath)
        if actual_sha != str(entry["sha256"]):
            errors.append(
                f"SHA-256 mismatch for {fpath.name}: expected {entry['sha256']}, got {actual_sha}"
            )
            continue
        verified += 1

    return {"ok": len(errors) == 0, "verified_count": verified, "errors": errors}


class PolyHavenFetcher:
    """Stdlib-only (urllib.request) CC0 asset fetcher for Poly Haven API.

    Intended to run on the host / outside network-isolated bwrap workers.
    Enforces a strict 1k/2k resolution cap, local SHA-256 disk caching (zero network
    calls on cache hit), and atomic `sources_manifest.json` provenance logging.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        api_base_url: str = "https://api.polyhaven.com",
        manifest_path: str | Path | None = None,
        timeout_sec: float = 30.0,
        user_agent: str = "Mozilla/5.0 (compatible; OmniForge-AssetFetcher/1.0)",
    ):
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_base_url = str(api_base_url).rstrip("/")
        self.manifest_path = (
            Path(manifest_path).resolve()
            if manifest_path is not None
            else (self.cache_dir / "sources_manifest.json")
        )
        self.timeout_sec = float(timeout_sec)
        self.user_agent = str(user_agent)

    def _http_get_bytes(self, url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return resp.read()

    def _http_get_json(self, url: str) -> dict[str, Any]:
        payload = self._http_get_bytes(url)
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from {url}, got {type(data).__name__}")
        return data

    def _load_manifest(self) -> dict[str, Any]:
        if self.manifest_path.is_file():
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), list):
                return data
        return {
            "schema_version": "1.0",
            "source": "polyhaven",
            "license": "CC0-1.0",
            "assets": {},
            "entries": [],
        }

    def _save_manifest(self, data: dict[str, Any]) -> Path:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.parent / f".{self.manifest_path.name}.tmp"
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.manifest_path)
        return self.manifest_path

    def _cache_key(self, kind: str, asset_id: str, resolution: str, extra: str = "") -> str:
        return f"{kind}:{asset_id}:{resolution}" + (f":{extra}" if extra else "")

    def _try_get_cached_asset(self, cache_key: str) -> dict[str, Any] | None:
        manifest = self._load_manifest()
        asset_rec = manifest.get("assets", {}).get(cache_key)
        if not isinstance(asset_rec, dict):
            return None
        file_hashes = asset_rec.get("files", {})
        if not isinstance(file_hashes, dict) or not file_hashes:
            return None
        for path_str, expected_sha in file_hashes.items():
            fp = Path(path_str)
            if not fp.is_file():
                return None
            if compute_sha256(fp) != str(expected_sha):
                return None
        return dict(asset_rec)

    def _download_file(self, url: str, target_path: Path) -> dict[str, Any]:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        data = self._http_get_bytes(url)
        tmp = target_path.parent / f".{target_path.name}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, target_path)
        sha = compute_sha256(target_path)
        return {
            "url": url,
            "source": "polyhaven",
            "license": "CC0-1.0",
            "path": str(target_path.resolve()),
            "size_bytes": len(data),
            "sha256": sha,
            "fetched_at": time.time(),
        }

    def _record_entries(
        self,
        cache_key: str,
        asset_meta: dict[str, Any],
        new_entries: list[dict[str, Any]],
    ) -> None:
        manifest = self._load_manifest()
        entries_by_path: dict[str, dict[str, Any]] = {
            str(e["path"]): e for e in manifest.get("entries", []) if isinstance(e, dict) and "path" in e
        }
        for e in new_entries:
            entries_by_path[str(e["path"])] = e
        manifest["entries"] = list(entries_by_path.values())
        manifest.setdefault("assets", {})[cache_key] = asset_meta
        self._save_manifest(manifest)

    def fetch_model(
        self,
        asset_id: str,
        *,
        resolution: str = "1k",
    ) -> dict[str, Any]:
        """Download a Poly Haven 3D model (.gltf + .bin + textures, or .glb) at 1k or 2k."""
        res = _validate_resolution(resolution)
        ckey = self._cache_key("model", asset_id, res)
        cached = self._try_get_cached_asset(ckey)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        api_url = f"{self.api_base_url}/files/{asset_id}"
        files_json = self._http_get_json(api_url)

        fmt_block = files_json.get("gltf") or files_json.get("glb")
        if not isinstance(fmt_block, dict) or res not in fmt_block:
            raise KeyError(
                f"Model {asset_id!r} has no gltf/glb entry for resolution {res!r} at {api_url}"
            )
        res_block = fmt_block[res]
        if not isinstance(res_block, dict):
            raise ValueError(f"Invalid resolution block for model {asset_id!r} ({res})")

        primary_spec = res_block.get("gltf") or res_block.get("glb")
        if primary_spec is None:
            # Fallback to first dict value in res_block
            primary_spec = next((v for v in res_block.values() if isinstance(v, dict) and "url" in v), None)
        if not isinstance(primary_spec, dict) or "url" not in primary_spec:
            raise KeyError(f"Model {asset_id!r} ({res}) missing primary download URL")

        primary_url = str(primary_spec["url"])
        primary_filename = Path(primary_url.split("?", 1)[0]).name or f"{asset_id}_{res}.gltf"
        model_dir = self.cache_dir / "models" / asset_id / res
        primary_path = model_dir / primary_filename

        downloaded_entries: list[dict[str, Any]] = []
        file_hashes: dict[str, str] = {}

        entry = self._download_file(primary_url, primary_path)
        downloaded_entries.append(entry)
        file_hashes[entry["path"]] = entry["sha256"]

        includes = primary_spec.get("include", {})
        if isinstance(includes, dict):
            for rel_name, inc_spec in includes.items():
                if not isinstance(inc_spec, dict) or "url" not in inc_spec:
                    continue
                inc_path = model_dir / _safe_relpath(rel_name)
                inc_entry = self._download_file(str(inc_spec["url"]), inc_path)
                downloaded_entries.append(inc_entry)
                file_hashes[inc_entry["path"]] = inc_entry["sha256"]

        asset_meta = {
            "kind": "model",
            "asset_id": asset_id,
            "resolution": res,
            "primary_path": str(primary_path.resolve()),
            "files": file_hashes,
            "manifest_path": str(self.manifest_path),
        }
        self._record_entries(ckey, asset_meta, downloaded_entries)
        asset_meta["cache_hit"] = False
        return asset_meta

    def fetch_texture(
        self,
        asset_id: str,
        *,
        resolution: str = "1k",
        maps: Sequence[str] = ("Diffuse", "Roughness", "Normal"),
        preferred_ext: str = "jpg",
    ) -> dict[str, Any]:
        """Download PBR texture maps (Diffuse, Roughness, Normal, etc.) at 1k or 2k."""
        res = _validate_resolution(resolution)
        norm_maps = tuple(str(m) for m in maps)
        ckey = self._cache_key("texture", asset_id, res, ",".join(norm_maps))
        cached = self._try_get_cached_asset(ckey)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        api_url = f"{self.api_base_url}/files/{asset_id}"
        files_json = self._http_get_json(api_url)

        tex_dir = self.cache_dir / "textures" / asset_id / res
        downloaded_entries: list[dict[str, Any]] = []
        file_hashes: dict[str, str] = {}
        resolved_maps: dict[str, str] = {}

        for map_req in norm_maps:
            aliases = _TEXTURE_MAP_ALIASES.get(map_req.lower(), (map_req,))
            map_block = None
            for alias in aliases:
                if alias in files_json and isinstance(files_json[alias], dict):
                    map_block = files_json[alias]
                    break
            if map_block is None or res not in map_block:
                raise KeyError(
                    f"Texture {asset_id!r} missing map {map_req!r} at resolution {res!r}"
                )
            res_block = map_block[res]
            spec = res_block.get(preferred_ext) or next(
                (v for v in res_block.values() if isinstance(v, dict) and "url" in v),
                None,
            )
            if not isinstance(spec, dict) or "url" not in spec:
                raise KeyError(f"Texture {asset_id!r} map {map_req!r} ({res}) missing URL")

            url = str(spec["url"])
            fname = Path(url.split("?", 1)[0]).name or f"{asset_id}_{map_req}_{res}.{preferred_ext}"
            entry = self._download_file(url, tex_dir / fname)
            downloaded_entries.append(entry)
            file_hashes[entry["path"]] = entry["sha256"]
            resolved_maps[map_req] = entry["path"]

        asset_meta = {
            "kind": "texture",
            "asset_id": asset_id,
            "resolution": res,
            "maps": resolved_maps,
            "files": file_hashes,
            "manifest_path": str(self.manifest_path),
        }
        self._record_entries(ckey, asset_meta, downloaded_entries)
        asset_meta["cache_hit"] = False
        return asset_meta

    def fetch_hdri(
        self,
        asset_id: str,
        *,
        resolution: str = "1k",
        preferred_ext: str = "exr",
    ) -> dict[str, Any]:
        """Download a Poly Haven HDRI environment map at 1k or 2k."""
        res = _validate_resolution(resolution)
        ckey = self._cache_key("hdri", asset_id, res, preferred_ext)
        cached = self._try_get_cached_asset(ckey)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        api_url = f"{self.api_base_url}/files/{asset_id}"
        files_json = self._http_get_json(api_url)

        hdri_block = files_json.get("hdri")
        if not isinstance(hdri_block, dict) or res not in hdri_block:
            raise KeyError(f"HDRI {asset_id!r} has no entry for resolution {res!r}")
        res_block = hdri_block[res]
        spec = (
            res_block.get(preferred_ext)
            or res_block.get("hdr")
            or next((v for v in res_block.values() if isinstance(v, dict) and "url" in v), None)
        )
        if not isinstance(spec, dict) or "url" not in spec:
            raise KeyError(f"HDRI {asset_id!r} ({res}) missing download URL")

        url = str(spec["url"])
        fname = Path(url.split("?", 1)[0]).name or f"{asset_id}_{res}.{preferred_ext}"
        hdri_path = self.cache_dir / "hdri" / asset_id / res / fname

        entry = self._download_file(url, hdri_path)
        asset_meta = {
            "kind": "hdri",
            "asset_id": asset_id,
            "resolution": res,
            "primary_path": entry["path"],
            "files": {entry["path"]: entry["sha256"]},
            "manifest_path": str(self.manifest_path),
        }
        self._record_entries(ckey, asset_meta, [entry])
        asset_meta["cache_hit"] = False
        return asset_meta

    def verify_manifest(self) -> dict[str, Any]:
        """Verify all files recorded in this fetcher's sources_manifest.json."""
        return verify_sources_manifest(self.manifest_path)
