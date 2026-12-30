"""Generator and updater for .forge/job_manifest.json (sequential_stateful vs parallel_dag & GPU offload)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..kernel.contracts import CartridgeContract

GPU_OFFLOAD_THRESHOLD_MIB = 300.0


@dataclass(frozen=True)
class JobEntry:
    step_id: str
    cartridge_id: str
    execution_mode: str
    compute_class: str
    estimated_scene_mib: float
    target_host: str
    reason: str
    cartridge_path: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    output_socket: str = ""
    seed: int = 0
    status: str = "planned"
    input_blend: str | None = None
    output_blend: str | None = None
    executed_device: str | None = None
    compute_device_type: str | None = None
    error: str | None = None


def classify_job(
    step_id: str,
    contract: CartridgeContract,
    *,
    estimated_scene_mib: float = 0.0,
    cartridge_path: str | Path = "",
    params: dict[str, Any] | None = None,
    seed: int = 0,
    status: str = "planned",
    input_blend: str | Path | None = None,
) -> JobEntry:
    """Route heavy or GPU-class jobs to gpu_host while keeping stateful jobs sequential."""
    cpath = str(Path(cartridge_path).resolve()) if cartridge_path else ""
    in_blend = str(Path(input_blend).resolve()) if input_blend else None
    pdict = dict(params) if params is not None else {}

    if contract.execution_mode == "sequential_stateful":
        target = "gpu_host" if (
            contract.compute_class == "gpu_heavy" or estimated_scene_mib > GPU_OFFLOAD_THRESHOLD_MIB
        ) else "local_vm"
        reason = "sequential_stateful requires ordered execution"
        if target == "gpu_host":
            reason += f"; offloaded (> {GPU_OFFLOAD_THRESHOLD_MIB:.0f} MiB or gpu_heavy)"
        return JobEntry(
            step_id=step_id,
            cartridge_id=contract.id,
            execution_mode=contract.execution_mode,
            compute_class=contract.compute_class,
            estimated_scene_mib=round(estimated_scene_mib, 2),
            target_host=target,
            reason=reason,
            cartridge_path=cpath,
            params=pdict,
            output_socket=contract.output_socket,
            seed=int(seed),
            status=status,
            input_blend=in_blend,
        )

    if contract.compute_class == "gpu_heavy" or estimated_scene_mib > GPU_OFFLOAD_THRESHOLD_MIB:
        return JobEntry(
            step_id=step_id,
            cartridge_id=contract.id,
            execution_mode=contract.execution_mode,
            compute_class=contract.compute_class,
            estimated_scene_mib=round(estimated_scene_mib, 2),
            target_host="gpu_host",
            reason=f"parallel_dag offloaded to GPU host (scene={estimated_scene_mib:.1f} MiB, class={contract.compute_class})",
            cartridge_path=cpath,
            params=pdict,
            output_socket=contract.output_socket,
            seed=int(seed),
            status=status,
            input_blend=in_blend,
        )

    return JobEntry(
        step_id=step_id,
        cartridge_id=contract.id,
        execution_mode=contract.execution_mode,
        compute_class=contract.compute_class,
        estimated_scene_mib=round(estimated_scene_mib, 2),
        target_host="local_vm",
        reason="fits local CPU VM budget (max_concurrent_heavy_workers=1)",
        cartridge_path=cpath,
        params=pdict,
        output_socket=contract.output_socket,
        seed=int(seed),
        status=status,
        input_blend=in_blend,
    )


def _build_manifest_payload(
    items: list[dict[str, Any]],
    *,
    max_concurrent_heavy_workers: int = 1,
    output_blend: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "1.1",
        "generated_at": time.time(),
        "vm_policy": {
            "max_concurrent_heavy_workers": int(max_concurrent_heavy_workers),
            "gpu_offload_threshold_mib": GPU_OFFLOAD_THRESHOLD_MIB,
        },
        "summary": {
            "total": len(items),
            "sequential_stateful": sum(1 for i in items if i.get("execution_mode") == "sequential_stateful"),
            "parallel_dag": sum(1 for i in items if i.get("execution_mode") == "parallel_dag"),
            "gpu_offload_count": sum(1 for i in items if i.get("target_host") == "gpu_host"),
            "deferred_count": sum(1 for i in items if i.get("status") == "deferred_to_gpu_host"),
            "completed_count": sum(1 for i in items if i.get("status") == "completed"),
        },
        "output_blend": output_blend,
        "jobs": items,
    }
    return payload


def write_job_manifest(
    forge_dir: str | Path,
    entries: Iterable[JobEntry],
    *,
    max_concurrent_heavy_workers: int = 1,
    output_blend: str | None = None,
) -> Path:
    forge_path = Path(forge_dir).resolve()
    forge_path.mkdir(parents=True, exist_ok=True)
    manifest_path = forge_path / "job_manifest.json"

    items = [asdict(e) for e in entries]
    payload = _build_manifest_payload(
        items,
        max_concurrent_heavy_workers=max_concurrent_heavy_workers,
        output_blend=output_blend,
    )
    tmp = forge_path / ".job_manifest.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest_path


def read_job_manifest(forge_dir: str | Path) -> dict[str, Any] | None:
    """Read .forge/job_manifest.json if present, else return None."""
    manifest_path = Path(forge_dir).resolve() / "job_manifest.json"
    if not manifest_path.is_file():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def update_job_manifest_entry(
    forge_dir: str | Path,
    step_id: str,
    updates: dict[str, Any],
    *,
    output_blend: str | None = None,
) -> Path:
    """Atomically update a single job entry (and optional top-level output_blend) in job_manifest.json."""
    forge_path = Path(forge_dir).resolve()
    manifest_path = forge_path / "job_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"job_manifest.json not found at {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs = list(raw.get("jobs", []))
    found = False
    for job in jobs:
        if job.get("step_id") == step_id:
            job.update(updates)
            found = True
            break
    if not found:
        raise KeyError(f"Step {step_id!r} not found in {manifest_path}")

    max_workers = int(raw.get("vm_policy", {}).get("max_concurrent_heavy_workers", 1))
    top_out = output_blend if output_blend is not None else raw.get("output_blend")
    payload = _build_manifest_payload(
        jobs,
        max_concurrent_heavy_workers=max_workers,
        output_blend=top_out,
    )
    tmp = forge_path / ".job_manifest.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest_path


def set_job_manifest_output_blend(
    forge_dir: str | Path,
    output_blend: str | Path,
) -> Path:
    """Atomically record the top-level output_blend path in .forge/job_manifest.json."""
    forge_path = Path(forge_dir).resolve()
    manifest_path = forge_path / "job_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"job_manifest.json not found at {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs = list(raw.get("jobs", []))
    max_workers = int(raw.get("vm_policy", {}).get("max_concurrent_heavy_workers", 1))
    payload = _build_manifest_payload(
        jobs,
        max_concurrent_heavy_workers=max_workers,
        output_blend=str(Path(output_blend).resolve()),
    )
    tmp = forge_path / ".job_manifest.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest_path
