"""Headless ephemeral worker for executing OmniForge cartridges in isolated subprocesses.

Isolation model:
- Default: process-level isolation (ephemeral subprocess, use_scripts=False, wall-clock
  timeout, PGID-wide VmRSS memory watchdog with SIGKILL, workspace-scoped TMPDIR/cache).
  This provides crash/timeout/RAM isolation without OS-level network sandboxing.
- Optional Linux hardening (`use_bwrap=True`): wraps the subprocess in `bubblewrap`
  with `--ro-bind / /`, writable `--bind <forge_dir> <forge_dir>`, and `--unshare-net`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..kernel.contracts import (
    CartridgeContract,
    StepContext,
    load_cartridge_contract,
)

DEFAULT_TIMEOUT_SEC = 120.0
DEFAULT_MAX_RSS_MIB = 2048.0


@dataclass(frozen=True)
class WorkerResult:
    step_id: str
    ok: bool
    output_socket: str
    owned_collection: str
    step_blend_path: Path | None = None
    export_dir: Path | None = None
    artifact_paths: tuple[str, ...] = ()
    sha256_manifest_path: Path | None = None
    data_table_path: Path | None = None
    peak_rss_mib: float = 0.0
    duration_sec: float = 0.0
    error: str = ""
    traceback_text: str = ""
    killed_reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _read_single_pid_rss_kb(pid: int) -> int:
    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1])
    except OSError:
        return 0
    return 0


def _read_proc_pgid(pid: int) -> int | None:
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        content = stat_path.read_text(encoding="utf-8", errors="ignore")
        rparen = content.rfind(")")
        if rparen == -1:
            return None
        fields = content[rparen + 2 :].split()
        # fields[0]=state, fields[1]=ppid, fields[2]=pgrp
        if len(fields) >= 3:
            return int(fields[2])
    except (OSError, ValueError):
        return None
    return None


def _read_proc_rss_mib(pgid_or_pid: int) -> float:
    """Sum VmRSS in MiB across the entire process group (PGID) on Linux."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0.0

    total_kb = 0
    matched_any = False
    try:
        for entry in proc_root.iterdir():
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            pgrp = _read_proc_pgid(pid)
            if pgrp == pgid_or_pid:
                matched_any = True
                total_kb += _read_single_pid_rss_kb(pid)
    except OSError:
        pass

    if not matched_any:
        total_kb = _read_single_pid_rss_kb(pgid_or_pid)
    return total_kb / 1024.0


def _kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            return


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(export_dir: Path, files: list[Path]) -> Path:
    manifest: dict[str, dict[str, Any]] = {}
    for fp in sorted(files):
        rel = fp.relative_to(export_dir).as_posix()
        manifest[rel] = {
            "sha256": compute_sha256(fp),
            "size_bytes": fp.stat().st_size,
        }
    manifest_path = export_dir / "sha256_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path


def build_workspace_env(forge_dir: Path) -> dict[str, str]:
    """Keep TMPDIR and caches strictly on Workspace FS, never /tmp."""
    tmp_dir = forge_dir / "tmp"
    cache_dir = forge_dir / "cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["XDG_CACHE_HOME"] = str(cache_dir)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMNIFORGE_WORKER"] = "1"

    pkg_parent = str(Path(__file__).resolve().parents[2])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
    return env


def _wrap_with_bwrap(cmd: list[str], forge_path: Path) -> list[str]:
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        raise FileNotFoundError("bubblewrap (bwrap) is not installed on this host")
    return [
        bwrap_bin,
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--bind", str(forge_path), str(forge_path),
        "--unshare-net",
        "--die-with-parent",
        "--",
        *cmd,
    ]


def run_cartridge_in_subprocess(
    *,
    step_id: str,
    cartridge_dir: str | Path,
    params: dict[str, Any] | None,
    forge_dir: str | Path,
    seed: int = 0,
    scene_metadata: dict[str, Any] | None = None,
    python_executable: str | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_rss_mib: float = DEFAULT_MAX_RSS_MIB,
    poll_interval_sec: float = 0.02,
    use_bwrap: bool = False,
) -> WorkerResult:
    """Execute a cartridge inside a fresh ephemeral headless subprocess."""
    forge_path = Path(forge_dir).resolve()
    step_outputs_dir = forge_path / "step_outputs"
    exports_dir = forge_path / "exports" / step_id
    tmp_dir = forge_path / "tmp"
    step_outputs_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    contract = load_cartridge_contract(cartridge_dir)
    resolved_params = contract.resolve_inputs(params)
    owned_collection = f"forge::step::{step_id}"

    payload_path = tmp_dir / f"payload_{step_id}.json"
    result_path = tmp_dir / f"result_{step_id}.json"
    if result_path.exists():
        result_path.unlink()

    payload = {
        "step_id": step_id,
        "cartridge_dir": str(Path(cartridge_dir).resolve()),
        "params": resolved_params,
        "seed": int(seed),
        "owned_collection": owned_collection,
        "step_blend_path": str(step_outputs_dir / f"{step_id}.blend"),
        "export_dir": str(exports_dir),
        "result_path": str(result_path),
        "scene_metadata": scene_metadata or {},
    }
    payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    py_exe = python_executable or sys.executable
    cmd = [py_exe, "-m", "omniforge_core.sandbox.worker", "--payload", str(payload_path)]
    if use_bwrap:
        cmd = _wrap_with_bwrap(cmd, forge_path)

    env = build_workspace_env(forge_path)

    t0 = time.monotonic()
    peak_rss = 0.0
    killed_reason = ""

    popen_kwargs: dict[str, Any] = {
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)

    while proc.poll() is None:
        elapsed = time.monotonic() - t0
        rss = _read_proc_rss_mib(proc.pid)
        if rss > peak_rss:
            peak_rss = rss

        if elapsed > timeout_sec:
            killed_reason = f"TIMEOUT_EXCEEDED ({elapsed:.2f}s > {timeout_sec:.2f}s)"
            _kill_process_tree(proc)
            break

        if max_rss_mib > 0 and rss > max_rss_mib:
            killed_reason = f"MEMORY_LIMIT_EXCEEDED ({rss:.1f} MiB > {max_rss_mib:.1f} MiB)"
            _kill_process_tree(proc)
            break

        time.sleep(poll_interval_sec)

    stdout_text, stderr_text = proc.communicate()
    duration = time.monotonic() - t0

    if killed_reason:
        return WorkerResult(
            step_id=step_id,
            ok=False,
            output_socket=contract.output_socket,
            owned_collection=owned_collection,
            peak_rss_mib=round(peak_rss, 2),
            duration_sec=round(duration, 3),
            error=killed_reason,
            traceback_text=stderr_text[-4000:],
            killed_reason=killed_reason,
        )

    if result_path.is_file():
        raw = json.loads(result_path.read_text(encoding="utf-8"))
        return WorkerResult(
            step_id=step_id,
            ok=bool(raw.get("ok", False)),
            output_socket=raw.get("output_socket", contract.output_socket),
            owned_collection=raw.get("owned_collection", owned_collection),
            step_blend_path=Path(raw["step_blend_path"]) if raw.get("step_blend_path") else None,
            export_dir=Path(raw["export_dir"]) if raw.get("export_dir") else None,
            artifact_paths=tuple(raw.get("artifact_paths", [])),
            sha256_manifest_path=Path(raw["sha256_manifest_path"]) if raw.get("sha256_manifest_path") else None,
            data_table_path=Path(raw["data_table_path"]) if raw.get("data_table_path") else None,
            peak_rss_mib=round(max(peak_rss, float(raw.get("peak_rss_mib", 0.0))), 2),
            duration_sec=round(duration, 3),
            error=str(raw.get("error", "")),
            traceback_text=str(raw.get("traceback_text", "")),
            extra=dict(raw.get("extra", {})),
        )

    return WorkerResult(
        step_id=step_id,
        ok=False,
        output_socket=contract.output_socket,
        owned_collection=owned_collection,
        peak_rss_mib=round(peak_rss, 2),
        duration_sec=round(duration, 3),
        error=f"Worker exited with code {proc.returncode} without writing result manifest",
        traceback_text=(stderr_text or stdout_text)[-4000:],
    )


def _load_entrypoint(cartridge_dir: Path, contract: CartridgeContract):
    script_path = (cartridge_dir / contract.module_file).resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Cartridge entrypoint script not found: {script_path}")

    spec = importlib.util.spec_from_file_location(f"omniforge_cartridge_{contract.id}", str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load cartridge module from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, contract.function_name, None)
    if not callable(fn):
        raise AttributeError(f"Entrypoint function {contract.function_name!r} not found in {script_path}")
    return fn


def _execute_worker_payload(payload: dict[str, Any]) -> dict[str, Any]:
    step_id = payload["step_id"]
    cartridge_dir = Path(payload["cartridge_dir"]).resolve()
    params = payload["params"]
    seed = int(payload.get("seed", 0))
    owned_collection_name = payload["owned_collection"]
    step_blend_path = Path(payload["step_blend_path"]).resolve()
    export_dir = Path(payload["export_dir"]).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    scene_metadata = payload.get("scene_metadata", {})

    contract = load_cartridge_contract(cartridge_dir)
    needs_bpy = contract.output_socket in ("mesh", "collection", "export_bundle")
    bpy_mod = None
    owned_col = None

    if needs_bpy:
        import bpy as bpy_mod  # type: ignore
        from ..compat.compat_53 import (
            disable_auto_run_scripts,
            ensure_blender_53,
            force_cpu_compositor,
            purge_orphans,
            save_atomic_compressed_blend,
        )

        ensure_blender_53(bpy_mod)
        disable_auto_run_scripts(bpy_mod)

        bpy_mod.ops.wm.read_factory_settings(use_empty=True)
        disable_auto_run_scripts(bpy_mod)
        force_cpu_compositor(bpy_mod.context.scene)

        owned_col = bpy_mod.data.collections.new(owned_collection_name)
        bpy_mod.context.scene.collection.children.link(owned_col)

    build_fn = _load_entrypoint(cartridge_dir, contract)

    ctx = StepContext(
        step_id=step_id,
        owned_collection_name=owned_collection_name,
        export_dir=export_dir,
        seed=seed,
        scene_metadata=scene_metadata,
        _collection=owned_col,
    )

    ret = build_fn(ctx, params)

    result: dict[str, Any] = {
        "ok": True,
        "step_id": step_id,
        "output_socket": contract.output_socket,
        "owned_collection": owned_collection_name,
        "export_dir": str(export_dir),
        "peak_rss_mib": _read_proc_rss_mib(os.getpid()),
        "extra": {},
    }

    if contract.output_socket in ("mesh", "collection"):
        for obj in owned_col.all_objects:
            if "forge_role" not in obj:
                obj["forge_role"] = "render_primary"
        purge_orphans(bpy_mod=bpy_mod)
        saved = save_atomic_compressed_blend(step_blend_path, bpy_mod=bpy_mod)
        result["step_blend_path"] = str(saved)
        result["extra"]["object_count"] = len(list(owned_col.all_objects))

    elif contract.output_socket == "data_table":
        table_path = export_dir / f"{step_id}.json"
        if isinstance(ret, (str, Path)) and Path(ret).is_file():
            table_path = Path(ret).resolve()
        else:
            table_path.write_text(json.dumps(ret, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest_path = write_sha256_manifest(export_dir, [table_path])
        result["data_table_path"] = str(table_path)
        result["artifact_paths"] = [str(table_path)]
        result["sha256_manifest_path"] = str(manifest_path)

    elif contract.output_socket == "export_bundle":
        if owned_col is not None and len(list(owned_col.all_objects)) > 0:
            for obj in owned_col.all_objects:
                if "forge_role" not in obj:
                    obj["forge_role"] = "render_primary"
            purge_orphans(bpy_mod=bpy_mod)
            saved = save_atomic_compressed_blend(step_blend_path, bpy_mod=bpy_mod)
            result["step_blend_path"] = str(saved)

        files = [
            p for p in sorted(export_dir.rglob("*"))
            if p.is_file() and p.name != "sha256_manifest.json"
        ]
        manifest_path = write_sha256_manifest(export_dir, files)
        result["artifact_paths"] = [str(p) for p in files]
        result["sha256_manifest_path"] = str(manifest_path)

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniForge isolated headless worker")
    parser.add_argument("--payload", required=True, help="Path to step payload JSON")
    args = parser.parse_args(argv)

    payload_path = Path(args.payload).resolve()
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    result_path = Path(payload["result_path"]).resolve()

    try:
        res = _execute_worker_payload(payload)
        result_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as exc:
        err_res = {
            "ok": False,
            "step_id": payload.get("step_id", ""),
            "output_socket": "collection",
            "owned_collection": payload.get("owned_collection", ""),
            "peak_rss_mib": _read_proc_rss_mib(os.getpid()),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback_text": traceback.format_exc(),
        }
        result_path.write_text(json.dumps(err_res, indent=2, ensure_ascii=False), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
