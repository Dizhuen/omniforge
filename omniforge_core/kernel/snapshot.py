"""Atomic compressed snapshots on the Workspace filesystem (no EXDEV)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ..compat.compat_53 import purge_orphans, save_atomic_compressed_blend


@dataclass(frozen=True)
class SnapshotRecord:
    snapshot_id: str
    path: Path
    created_at: float
    label: str
    size_bytes: int


class SnapshotManager:
    """Manages atomic compressed .blend snapshots inside .forge/snapshots/."""

    def __init__(self, forge_dir: str | Path):
        self.forge_dir = Path(forge_dir).resolve()
        self.snapshots_dir = self.forge_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.snapshots_dir / "index.json"

    def create_snapshot(self, label: str = "pre_step", bpy_mod=None) -> SnapshotRecord:
        ts = time.time()
        safe_label = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in label)[:40]
        snap_id = f"{int(ts * 1000)}_{safe_label}"
        target = self.snapshots_dir / f"{snap_id}.blend"

        saved_path = save_atomic_compressed_blend(target, bpy_mod=bpy_mod)
        rec = SnapshotRecord(
            snapshot_id=snap_id,
            path=saved_path,
            created_at=ts,
            label=label,
            size_bytes=saved_path.stat().st_size,
        )
        self._append_index(rec)
        return rec

    def rollback(self, snapshot_id: str | None = None, bpy_mod=None) -> SnapshotRecord:
        """Load the target (or latest) snapshot and purge orphan data-blocks."""
        if bpy_mod is None:
            import bpy as bpy_mod  # type: ignore

        records = self.list_snapshots()
        if not records:
            raise FileNotFoundError("No snapshots available for rollback")

        if snapshot_id is None:
            target = records[-1]
        else:
            matches = [r for r in records if r.snapshot_id == snapshot_id]
            if not matches:
                raise KeyError(f"Snapshot {snapshot_id!r} not found")
            target = matches[0]

        if not target.path.is_file():
            raise FileNotFoundError(f"Snapshot file missing on disk: {target.path}")

        bpy_mod.ops.wm.open_mainfile(filepath=str(target.path), load_ui=False)
        purge_orphans(bpy_mod=bpy_mod)
        return target

    def list_snapshots(self) -> list[SnapshotRecord]:
        if not self._index_path.is_file():
            return []
        raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        out: list[SnapshotRecord] = []
        for item in raw:
            p = Path(item["path"])
            if p.is_file():
                out.append(
                    SnapshotRecord(
                        snapshot_id=item["snapshot_id"],
                        path=p,
                        created_at=float(item["created_at"]),
                        label=item["label"],
                        size_bytes=p.stat().st_size,
                    )
                )
        return out

    def _append_index(self, rec: SnapshotRecord) -> None:
        existing = []
        if self._index_path.is_file():
            existing = json.loads(self._index_path.read_text(encoding="utf-8"))
        existing.append(
            {
                "snapshot_id": rec.snapshot_id,
                "path": str(rec.path),
                "created_at": rec.created_at,
                "label": rec.label,
                "size_bytes": rec.size_bytes,
            }
        )
        tmp = self.snapshots_dir / ".index.json.tmp"
        tmp.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        tmp.replace(self._index_path)
