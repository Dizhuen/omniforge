"""Isolated Blender 5.3.1 quarantine smoke runner for third-party extensions."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..sandbox.platform_limits import ProcessResourceGuard, wrap_with_bwrap
from .introspector import (
    introspect_extension_zip,
    patch_quarantined_extension_for_53,
    safe_extract_zip,
)

_BWRAP_PROBE_OK: bool | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def _is_bwrap_usable() -> bool:
    global _BWRAP_PROBE_OK
    if _BWRAP_PROBE_OK is not None:
        return _BWRAP_PROBE_OK
    if sys.platform != "linux" or not shutil.which("bwrap"):
        _BWRAP_PROBE_OK = False
        return False
    try:
        proc = subprocess.run(
            [
                shutil.which("bwrap") or "bwrap",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--unshare-net",
                "--die-with-parent",
                "--",
                "/bin/true",
            ],
            capture_output=True,
            timeout=5.0,
            check=False,
        )
        _BWRAP_PROBE_OK = proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        _BWRAP_PROBE_OK = False
    return _BWRAP_PROBE_OK


@dataclass(frozen=True)
class ExtensionSmokeResult:
    """Result of isolated Blender 5.3.1 headless smoke testing for a quarantined extension."""

    ok: bool
    ext_id: str
    version: str
    zip_sha256: str
    verdict: str
    operator_idname: str | None
    patched_53: bool
    patches_applied: int
    created_objects: int
    total_verts: int
    nan_verts: int
    deprecation_warnings: int
    warnings: tuple[str, ...]
    used_bwrap: bool
    duration_sec: float
    error: str
    verified_registry_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "ext_id": self.ext_id,
            "version": self.version,
            "zip_sha256": self.zip_sha256,
            "verdict": self.verdict,
            "operator_idname": self.operator_idname,
            "patched_53": bool(self.patched_53),
            "patches_applied": int(self.patches_applied),
            "created_objects": int(self.created_objects),
            "total_verts": int(self.total_verts),
            "nan_verts": int(self.nan_verts),
            "deprecation_warnings": int(self.deprecation_warnings),
            "warnings": list(self.warnings),
            "used_bwrap": bool(self.used_bwrap),
            "duration_sec": round(float(self.duration_sec), 4),
            "error": self.error,
            "verified_registry_path": self.verified_registry_path,
        }


def _select_target_operator(report_operators: tuple[Any, ...], explicit: str | None) -> str | None:
    if explicit:
        return str(explicit).strip()
    for op in report_operators:
        if not op.has_modal and op.has_execute and "." in op.bl_idname and not op.bl_idname.startswith("unknown."):
            return op.bl_idname
    for op in report_operators:
        if not op.has_modal and "." in op.bl_idname and not op.bl_idname.startswith("unknown."):
            return op.bl_idname
    return None


def _update_verified_extensions_registry(
    workspace_dir: Path,
    result: ExtensionSmokeResult,
) -> Path:
    forge_dir = workspace_dir if workspace_dir.name == ".forge" else (workspace_dir / ".forge")
    reg_path = forge_dir / "verified_extensions.json"
    if reg_path.is_file():
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {"schema_version": 1, "extensions": {}}
    else:
        data = {"schema_version": 1, "extensions": {}}

    extensions = data.setdefault("extensions", {})
    extensions[result.ext_id] = {
        "ext_id": result.ext_id,
        "version": result.version,
        "zip_sha256": result.zip_sha256,
        "verdict": result.verdict,
        "operator_idname": result.operator_idname,
        "patched_53": result.patched_53,
        "patches_applied": result.patches_applied,
        "created_objects": result.created_objects,
        "total_verts": result.total_verts,
        "nan_verts": result.nan_verts,
        "deprecation_warnings": result.deprecation_warnings,
        "used_bwrap": result.used_bwrap,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return _write_json_atomic(reg_path, data)


def smoke_test_extension_in_worker(
    zip_path: str | Path,
    workspace_dir: str | Path,
    *,
    operator_idname: str | None = None,
    operator_kwargs: dict[str, Any] | None = None,
    auto_patch_53: bool = True,
    timeout_sec: float = 30.0,
    max_rss_mib: float = 2048.0,
    use_bwrap: bool = True,
) -> ExtensionSmokeResult:
    """Run an extension ZIP inside an isolated Blender 5.3.1 subprocess (bwrap + ProcessResourceGuard).

    Verifies register() -> operator call -> non-empty NaN-free geometry -> 0 deprecation warnings -> unregister().
    Persists verified extensions atomically into `<workspace>/.forge/verified_extensions.json`.
    """
    t0 = time.monotonic()
    src_zip = Path(zip_path).resolve()
    if not src_zip.is_file():
        raise FileNotFoundError(f"Extension ZIP not found: {src_zip}")
    ws_dir = Path(workspace_dir).resolve()
    forge_dir = ws_dir if ws_dir.name == ".forge" else (ws_dir / ".forge")
    quarantine_root = forge_dir / "extension_quarantine" / f"smoke_{uuid.uuid4().hex[:10]}"
    unpacked_dir = quarantine_root / "unpacked"
    unpacked_dir.mkdir(parents=True, exist_ok=True)

    zip_sha = _sha256_file(src_zip)
    report = introspect_extension_zip(src_zip, unpack_dir=unpacked_dir)

    patched_53 = False
    patches_applied = 0
    if auto_patch_53 and any(rf.code == "DEPRECATED_53_USE_NODES" for rf in report.red_flags):
        patch_info = patch_quarantined_extension_for_53(unpacked_dir)
        patches_applied = int(patch_info.get("patches_applied", 0))
        patched_53 = patches_applied > 0

    target_op = _select_target_operator(report.operators, operator_idname)
    config_path = quarantine_root / "worker_config.json"
    result_path = quarantine_root / "worker_result.json"
    _write_json_atomic(
        config_path,
        {
            "unpacked_dir": str(unpacked_dir),
            "operator_idname": target_op,
            "operator_kwargs": dict(operator_kwargs or {}),
            "result_path": str(result_path),
        },
    )

    base_cmd = [
        sys.executable,
        "-m",
        "omniforge_core.extensions.sandbox_smoke",
        "--worker-config",
        str(config_path),
    ]
    used_bwrap = False
    cmd = base_cmd
    if use_bwrap and _is_bwrap_usable():
        cmd = wrap_with_bwrap(base_cmd, quarantine_root)
        used_bwrap = True

    repo_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root

    popen_kwargs: dict[str, Any] = {
        "cwd": str(quarantine_root),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "env": env,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    guard = ProcessResourceGuard(proc, max_rss_mib=float(max_rss_mib))
    timed_out = False
    rss_exceeded = False
    stdout = ""
    stderr = ""
    try:
        deadline = time.monotonic() + float(timeout_sec)
        while proc.poll() is None:
            if time.monotonic() >= deadline:
                timed_out = True
                guard.kill()
                break
            if max_rss_mib > 0:
                rss = guard.read_rss_mib()
                if rss > float(max_rss_mib):
                    rss_exceeded = True
                    guard.kill()
                    break
            time.sleep(0.05)
        try:
            stdout, stderr = proc.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            guard.kill()
            stdout, stderr = proc.communicate()
    finally:
        guard.close()

    duration = time.monotonic() - t0

    if timed_out:
        return ExtensionSmokeResult(
            ok=False,
            ext_id=report.ext_id,
            version=report.version,
            zip_sha256=zip_sha,
            verdict=report.verdict,
            operator_idname=target_op,
            patched_53=patched_53,
            patches_applied=patches_applied,
            created_objects=0,
            total_verts=0,
            nan_verts=0,
            deprecation_warnings=0,
            warnings=(),
            used_bwrap=used_bwrap,
            duration_sec=duration,
            error=f"Extension smoke worker timed out after {timeout_sec}s",
            verified_registry_path=None,
        )

    if rss_exceeded:
        return ExtensionSmokeResult(
            ok=False,
            ext_id=report.ext_id,
            version=report.version,
            zip_sha256=zip_sha,
            verdict=report.verdict,
            operator_idname=target_op,
            patched_53=patched_53,
            patches_applied=patches_applied,
            created_objects=0,
            total_verts=0,
            nan_verts=0,
            deprecation_warnings=0,
            warnings=(),
            used_bwrap=used_bwrap,
            duration_sec=duration,
            error=f"Extension smoke worker exceeded RSS limit ({max_rss_mib} MiB)",
            verified_registry_path=None,
        )

    if not result_path.is_file():
        return ExtensionSmokeResult(
            ok=False,
            ext_id=report.ext_id,
            version=report.version,
            zip_sha256=zip_sha,
            verdict=report.verdict,
            operator_idname=target_op,
            patched_53=patched_53,
            patches_applied=patches_applied,
            created_objects=0,
            total_verts=0,
            nan_verts=0,
            deprecation_warnings=0,
            warnings=(),
            used_bwrap=used_bwrap,
            duration_sec=duration,
            error=f"Worker exited with rc={proc.returncode} without writing result JSON: {(stderr or stdout).strip()[:500]}",
            verified_registry_path=None,
        )

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    created_objects = int(payload.get("created_objects", 0))
    total_verts = int(payload.get("total_verts", 0))
    nan_verts = int(payload.get("nan_verts", 0))
    dep_warns = int(payload.get("deprecation_warnings", 0))
    warn_msgs = tuple(str(w) for w in payload.get("warnings", []))
    err_msg = str(payload.get("error", ""))

    ok = (
        proc.returncode == 0
        and err_msg == ""
        and created_objects >= 1
        and total_verts > 0
        and nan_verts == 0
        and dep_warns == 0
    )

    tentative = ExtensionSmokeResult(
        ok=ok,
        ext_id=report.ext_id,
        version=report.version,
        zip_sha256=zip_sha,
        verdict=report.verdict,
        operator_idname=target_op,
        patched_53=patched_53,
        patches_applied=patches_applied,
        created_objects=created_objects,
        total_verts=total_verts,
        nan_verts=nan_verts,
        deprecation_warnings=dep_warns,
        warnings=warn_msgs,
        used_bwrap=used_bwrap,
        duration_sec=duration,
        error=err_msg,
        verified_registry_path=None,
    )

    if ok:
        reg_path = _update_verified_extensions_registry(ws_dir, tentative)
        return ExtensionSmokeResult(
            **{**tentative.__dict__, "verified_registry_path": str(reg_path)}
        )

    return tentative


def _load_addon_module(unpacked_dir: Path) -> Any:
    """Import an unpacked extension package or single-file module from quarantine."""
    if (unpacked_dir / "__init__.py").is_file():
        parent = str(unpacked_dir.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        return importlib.import_module(unpacked_dir.name)

    pkg_dirs = sorted(
        p for p in unpacked_dir.iterdir() if p.is_dir() and (p / "__init__.py").is_file()
    )
    if pkg_dirs:
        root_str = str(unpacked_dir)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        return importlib.import_module(pkg_dirs[0].name)

    py_files = sorted(unpacked_dir.glob("*.py"))
    if py_files:
        spec = importlib.util.spec_from_file_location("omniforge_quarantine_addon", py_files[0])
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {py_files[0]}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["omniforge_quarantine_addon"] = mod
        spec.loader.exec_module(mod)
        return mod

    raise ImportError(f"No loadable Python package or module found in {unpacked_dir}")


def _run_worker(config_path: Path) -> int:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    unpacked_dir = Path(cfg["unpacked_dir"]).resolve()
    operator_idname = cfg.get("operator_idname")
    operator_kwargs = dict(cfg.get("operator_kwargs") or {})
    result_path = Path(cfg["result_path"]).resolve()

    created_objects = 0
    total_verts = 0
    curve_points = 0
    nan_verts = 0
    dep_warnings = 0
    warn_list: list[str] = []
    error = ""

    try:
        import bpy  # type: ignore

        from ..compat.compat_53 import disable_auto_run_scripts

        bpy.ops.wm.read_factory_settings(use_empty=True)
        disable_auto_run_scripts(bpy)

        before_obj_names = {obj.name for obj in bpy.data.objects}
        mod = None
        registered = False

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                mod = _load_addon_module(unpacked_dir)
                if not hasattr(mod, "register") or not callable(mod.register):
                    raise RuntimeError("Extension module does not expose a callable register() function")
                mod.register()
                registered = True

                if not operator_idname or "." not in str(operator_idname):
                    raise RuntimeError(
                        f"No valid headless operator_idname available to smoke test (got {operator_idname!r})"
                    )
                prefix, op_name = str(operator_idname).split(".", 1)
                op_ns = getattr(bpy.ops, prefix, None)
                if op_ns is None or not hasattr(op_ns, op_name):
                    raise RuntimeError(f"Operator 'bpy.ops.{prefix}.{op_name}' was not registered by extension")
                op_callable = getattr(op_ns, op_name)
                op_res = op_callable(**operator_kwargs)
                if isinstance(op_res, set) and "FINISHED" not in op_res:
                    raise RuntimeError(f"Operator '{operator_idname}' did not finish cleanly: {op_res!r}")

                depsgraph = bpy.context.evaluated_depsgraph_get()
                depsgraph.update()

                _GEOM_TYPES = ("MESH", "CURVE", "SURFACE", "META", "FONT")

                def _count_curve_spline_points(curve_obj) -> tuple[int, int]:
                    pts = 0
                    bad = 0
                    cdata = getattr(curve_obj, "data", None)
                    splines = getattr(cdata, "splines", None)
                    if splines is None:
                        return 0, 0
                    for spline in splines:
                        if getattr(spline, "type", "") == "BEZIER":
                            for bp in spline.bezier_points:
                                pts += 1
                                co = bp.co
                                if not (
                                    math.isfinite(co.x)
                                    and math.isfinite(co.y)
                                    and math.isfinite(co.z)
                                ):
                                    bad += 1
                        else:
                            for pt in spline.points:
                                pts += 1
                                co = pt.co
                                if not (
                                    math.isfinite(co[0])
                                    and math.isfinite(co[1])
                                    and math.isfinite(co[2])
                                ):
                                    bad += 1
                    return pts, bad

                def _count_eval_geometry(eval_obj, orig_obj=None) -> tuple[int, int, int]:
                    v_count = 0
                    bad_count = 0
                    c_pts = 0
                    obj_type = getattr(eval_obj, "type", "")
                    if obj_type not in _GEOM_TYPES:
                        return 0, 0, 0
                    mesh = None
                    try:
                        mesh = eval_obj.to_mesh()
                    except (RuntimeError, TypeError):
                        mesh = None
                    try:
                        if mesh is not None and len(mesh.vertices) > 0:
                            for v in mesh.vertices:
                                v_count += 1
                                co = v.co
                                if not (
                                    math.isfinite(co.x)
                                    and math.isfinite(co.y)
                                    and math.isfinite(co.z)
                                ):
                                    bad_count += 1
                    finally:
                        if mesh is not None:
                            eval_obj.to_mesh_clear()

                    if v_count == 0 and obj_type == "CURVE":
                        c_pts, c_bad = _count_curve_spline_points(eval_obj)
                        if c_pts == 0 and orig_obj is not None:
                            c_pts, c_bad = _count_curve_spline_points(orig_obj)
                        v_count += c_pts
                        bad_count += c_bad
                    return v_count, bad_count, c_pts

                curve_points = 0
                new_objs = [obj for obj in bpy.data.objects if obj.name not in before_obj_names]
                new_obj_names = {obj.name for obj in new_objs}
                created_objects = len(new_objs)
                counted_direct_names: set[str] = set()
                for obj in new_objs:
                    if obj.type in _GEOM_TYPES:
                        eval_obj = obj.evaluated_get(depsgraph)
                        vc, bc, cp = _count_eval_geometry(eval_obj, orig_obj=obj)
                        if vc > 0:
                            counted_direct_names.add(obj.name)
                        total_verts += vc
                        nan_verts += bc
                        curve_points += cp

                # Also inspect depsgraph.object_instances for EMPTY Collection Instances
                for inst in depsgraph.object_instances:
                    if not getattr(inst, "is_instance", False):
                        continue
                    parent = getattr(inst, "parent", None)
                    parent_orig = getattr(parent, "original", parent) if parent is not None else None
                    if parent_orig is None or parent_orig.name not in new_obj_names:
                        continue
                    inst_obj = getattr(inst, "object", None)
                    if inst_obj is None or getattr(inst_obj, "type", "") not in _GEOM_TYPES:
                        continue
                    inst_orig = getattr(inst_obj, "original", inst_obj)
                    if inst_orig is not None and inst_orig.name in counted_direct_names:
                        continue
                    vc, bc, cp = _count_eval_geometry(inst_obj, orig_obj=inst_orig)
                    total_verts += vc
                    nan_verts += bc
                    curve_points += cp
            finally:
                if registered and mod is not None and hasattr(mod, "unregister") and callable(mod.unregister):
                    mod.unregister()

            for w in caught:
                msg = f"{w.category.__name__}: {w.message}"
                warn_list.append(msg)
                lower = msg.lower()
                if issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning)) or (
                    "deprecated" in lower or "use_nodes" in lower
                ):
                    dep_warnings += 1

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    _write_json_atomic(
        result_path,
        {
            "created_objects": created_objects,
            "total_verts": total_verts,
            "curve_points": curve_points,
            "nan_verts": nan_verts,
            "deprecation_warnings": dep_warnings,
            "warnings": warn_list,
            "error": error,
        },
    )
    return 0 if error == "" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniForge isolated extension smoke worker")
    parser.add_argument("--worker-config", required=True, help="Path to worker JSON config")
    args = parser.parse_args(argv)
    return _run_worker(Path(args.worker_config).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
