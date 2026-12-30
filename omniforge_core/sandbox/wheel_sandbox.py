"""Isolated subprocess runner for heavy third-party Python wheels (trimesh, Pillow, scipy, etc.).

Never imports bpy and never installs C-extensions into Blender's embedded Python.
Enforces OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, workspace-scoped TMPDIR,
PGID-wide VmRSS limits, and fail-closed SHA-256 verification when `expected_sha256` is supplied.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .worker import _kill_process_tree, _read_proc_rss_mib, build_workspace_env, compute_sha256


@dataclass(frozen=True)
class WheelSandboxResult:
    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    peak_rss_mib: float
    payload: dict[str, Any] | None = None


def run_in_wheel_sandbox(
    script_path: str | Path,
    *,
    forge_dir: str | Path,
    input_payload: dict[str, Any] | None = None,
    venv_python: str | Path | None = None,
    expected_sha256: str | None = None,
    timeout_sec: float = 60.0,
    max_rss_mib: float = 1536.0,
) -> WheelSandboxResult:
    """Run a standalone Python script inside a wheel_sandbox venv subprocess."""
    resolved_script = Path(script_path).resolve()
    if not resolved_script.is_file():
        return WheelSandboxResult(
            ok=False,
            exit_code=-2,
            stdout="",
            stderr=f"SCRIPT_NOT_FOUND: {resolved_script}",
            peak_rss_mib=0.0,
        )

    if expected_sha256 is not None:
        actual_sha = compute_sha256(resolved_script)
        if actual_sha.lower() != expected_sha256.strip().lower():
            return WheelSandboxResult(
                ok=False,
                exit_code=-3,
                stdout="",
                stderr=(
                    f"SHA256_MISMATCH for {resolved_script.name}: "
                    f"expected={expected_sha256.strip().lower()} actual={actual_sha.lower()}"
                ),
                peak_rss_mib=0.0,
            )

    forge_path = Path(forge_dir).resolve()
    env = build_workspace_env(forge_path)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["OMNIFORGE_WHEEL_SANDBOX"] = "1"

    py_exe = str(venv_python) if venv_python else sys.executable
    cmd = [py_exe, str(resolved_script)]

    stdin_data = json.dumps(input_payload or {})
    t0 = time.monotonic()
    peak_rss = 0.0

    popen_kwargs: dict[str, Any] = {
        "env": env,
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    assert proc.stdin is not None
    proc.stdin.write(stdin_data)
    proc.stdin.close()

    killed_err = ""
    while proc.poll() is None:
        elapsed = time.monotonic() - t0
        rss = _read_proc_rss_mib(proc.pid)
        if rss > peak_rss:
            peak_rss = rss
        if elapsed > timeout_sec:
            killed_err = f"WHEEL_SANDBOX_TIMEOUT ({elapsed:.2f}s > {timeout_sec:.2f}s)"
            _kill_process_tree(proc)
            break
        if max_rss_mib > 0 and rss > max_rss_mib:
            killed_err = f"WHEEL_SANDBOX_OOM ({rss:.1f} MiB > {max_rss_mib:.1f} MiB)"
            _kill_process_tree(proc)
            break
        time.sleep(0.02)

    stdout_text, stderr_text = proc.communicate()
    if killed_err:
        return WheelSandboxResult(
            ok=False,
            exit_code=-9,
            stdout=stdout_text,
            stderr=f"{killed_err}\n{stderr_text}".strip(),
            peak_rss_mib=round(peak_rss, 2),
        )

    parsed_payload = None
    if stdout_text.strip():
        try:
            parsed_payload = json.loads(stdout_text.strip().splitlines()[-1])
        except json.JSONDecodeError:
            parsed_payload = None

    return WheelSandboxResult(
        ok=(proc.returncode == 0),
        exit_code=int(proc.returncode or 0),
        stdout=stdout_text,
        stderr=stderr_text,
        peak_rss_mib=round(peak_rss, 2),
        payload=parsed_payload,
    )
