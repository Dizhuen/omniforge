"""Blender 5.3.1 Extension (.zip) packager and validator."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

REQUIRED_MANIFEST_FIELDS = ("schema_version", "id", "version", "type", "blender_version_min")
EXCLUDED_DIR_NAMES = frozenset({"__pycache__", "tests", ".git", ".forge", ".pytest_cache"})
EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})
EXCLUDED_RELATIVE_PATHS = frozenset({"omniforge_core/blender_manifest.toml"})

_ROOT_EXTENSION_INIT = '''"""Blender 5.3.1 Extension root entrypoint delegating to omniforge_core."""

from . import omniforge_core


def register() -> None:
    omniforge_core.register()


def unregister() -> None:
    omniforge_core.unregister()
'''


def validate_blender_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Parse and strictly validate omniforge_core/blender_manifest.toml."""
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        raise FileNotFoundError(f"blender_manifest.toml not found: {mpath}")

    data = tomllib.loads(mpath.read_text(encoding="utf-8"))
    for field_name in REQUIRED_MANIFEST_FIELDS:
        if field_name not in data or not str(data[field_name]).strip():
            raise ValueError(f"blender_manifest.toml missing required field {field_name!r}")

    if "blender_version_max" in data:
        raise ValueError(
            "blender_manifest.toml must NOT define 'blender_version_max' "
            "(Blender 5.3+ forward-compatibility policy)"
        )

    if str(data["type"]).strip() != "add-on":
        raise ValueError(f"blender_manifest.toml type must be 'add-on', got {data['type']!r}")

    if str(data["blender_version_min"]).strip() != "5.3.0":
        raise ValueError(
            f"blender_manifest.toml blender_version_min must be '5.3.0', got {data['blender_version_min']!r}"
        )

    return data


def _should_exclude(rel_path: Path) -> bool:
    if rel_path.as_posix() in EXCLUDED_RELATIVE_PATHS:
        return True
    for part in rel_path.parts:
        if part in EXCLUDED_DIR_NAMES or part.startswith(".venv"):
            return True
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def build_blender_extension_zip(
    repo_root: str | Path,
    output_zip: str | Path,
    *,
    verify_import: bool = True,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Package omniforge_core/, playbooks/, and library/ into a clean Blender Extension .zip.

    Compatible with ``blender --command extension install-file``:
    - Places validated ``blender_manifest.toml`` and a thin ``__init__.py`` at the archive root
      (without duplicating ``omniforge_core/blender_manifest.toml``).
    - Includes ``omniforge_core/``, ``playbooks/``, and ``library/``.
    - Strictly excludes ``__pycache__``, ``*.pyc``, ``tests/``, ``.git/``, and ``.forge/``.
    - Verifies ZIP CRC integrity and importability of ``omniforge_core`` from an unpacked copy.
    """
    root = Path(repo_root).resolve()
    manifest_src = root / "omniforge_core" / "blender_manifest.toml"
    manifest = validate_blender_manifest(manifest_src)

    out_path = Path(output_zip).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_path.parent / f".{out_path.name}.tmp"

    packaged_files: list[str] = []
    source_dirs = ("omniforge_core", "playbooks", "library")
    for dirname in source_dirs:
        if not (root / dirname).is_dir():
            raise FileNotFoundError(f"Required extension directory missing: {root / dirname}")

    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            # 1. Root blender_manifest.toml & extension delegator __init__.py
            zf.write(manifest_src, arcname="blender_manifest.toml")
            packaged_files.append("blender_manifest.toml")

            zf.writestr("__init__.py", _ROOT_EXTENSION_INIT)
            packaged_files.append("__init__.py")

            # 2. Package omniforge_core/, playbooks/, library/ (excluding duplicate manifest)
            for dirname in source_dirs:
                base_dir = root / dirname
                for fp in sorted(base_dir.rglob("*")):
                    if not fp.is_file():
                        continue
                    rel = fp.relative_to(root)
                    if _should_exclude(rel):
                        continue
                    arcname = rel.as_posix()
                    zf.write(fp, arcname=arcname)
                    packaged_files.append(arcname)

        # 3. Verify ZIP archive integrity and exclusion invariants
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Corrupt ZIP member detected: {bad_member}")
            names = zf.namelist()
            manifest_members = [n for n in names if Path(n).name == "blender_manifest.toml"]
            if manifest_members != ["blender_manifest.toml"]:
                raise RuntimeError(
                    f"Expected exactly one root blender_manifest.toml in extension archive, got: {manifest_members}"
                )
            for name in names:
                parts = Path(name).parts
                if any(p in EXCLUDED_DIR_NAMES for p in parts) or name.endswith((".pyc", ".pyo")):
                    raise RuntimeError(f"Forbidden file leaked into extension archive: {name}")

        # 4. Unpack into a temporary directory and verify clean importability
        import_verified = False
        if verify_import:
            with tempfile.TemporaryDirectory(prefix="omniforge_ext_verify_") as tmp_dir:
                with zipfile.ZipFile(tmp_zip, "r") as zf:
                    zf.extractall(tmp_dir)
                py_exe = python_executable or sys.executable
                check_code = (
                    "import sys; "
                    f"sys.path.insert(0, {tmp_dir!r}); "
                    "import omniforge_core; "
                    "from omniforge_core.kernel.playbooks import load_all_playbooks; "
                    "from omniforge_core.packaging import validate_blender_manifest; "
                    f"validate_blender_manifest({str(Path(tmp_dir) / 'blender_manifest.toml')!r}); "
                    "pbs = load_all_playbooks(); "
                    "assert 'environment_modular' in pbs, f'missing playbooks: {list(pbs)}'; "
                    "print('OK')"
                )
                proc = subprocess.run(
                    [py_exe, "-I", "-c", check_code],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode != 0 or "OK" not in proc.stdout:
                    raise RuntimeError(
                        f"Unpacked extension import verification failed (rc={proc.returncode}): "
                        f"{proc.stderr.strip() or proc.stdout.strip()}"
                    )
                import_verified = True

        tmp_zip.replace(out_path)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink()
        raise

    return {
        "ok": True,
        "output_zip": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "file_count": len(packaged_files),
        "files": sorted(packaged_files),
        "import_verified": import_verified,
        "manifest": {
            "id": manifest["id"],
            "version": manifest["version"],
            "type": manifest["type"],
            "blender_version_min": manifest["blender_version_min"],
        },
    }
