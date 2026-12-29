"""Generator for .forge/job_manifest.json (sequential_stateful vs parallel_dag & GPU offload)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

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


def classify_job(
    step_id: str,
    contract: CartridgeContract,
    *,
    estimated_scene_mib: float = 0.0,
) -> JobEntry:
    """Route heavy or GPU-class jobs to gpu_host while keeping stateful jobs sequential."""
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
        )

    return JobEntry(
        step_id=step_id,
        cartridge_id=contract.id,
        execution_mode=contract.execution_mode,
        compute_class=contract.compute_class,
        estimated_scene_mib=round(estimated_scene_mib, 2),
        target_host="local_vm",
        reason="fits local CPU VM budget (max_concurrent_heavy_workers=1)",
    )


def write_job_manifest(
    forge_dir: str | Path,
    entries: Iterable[JobEntry],
    *,
    max_concurrent_heavy_workers: int = 1,
) -> Path:
    forge_path = Path(forge_dir).resolve()
    forge_path.mkdir(parents=True, exist_ok=True)
    manifest_path = forge_path / "job_manifest.json"

    items = [asdict(e) for e in entries]
    payload = {
        "schema_version": "1.0",
        "generated_at": time.time(),
        "vm_policy": {
            "max_concurrent_heavy_workers": int(max_concurrent_heavy_workers),
            "gpu_offload_threshold_mib": GPU_OFFLOAD_THRESHOLD_MIB,
        },
        "summary": {
            "total": len(items),
            "sequential_stateful": sum(1 for i in items if i["execution_mode"] == "sequential_stateful"),
            "parallel_dag": sum(1 for i in items if i["execution_mode"] == "parallel_dag"),
            "gpu_offload_count": sum(1 for i in items if i["target_host"] == "gpu_host"),
        },
        "jobs": items,
    }
    tmp = forge_path / ".job_manifest.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest_path
