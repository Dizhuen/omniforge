"""Blender 5.3.1 UI panel with mtime-cached JSON reads, Approval Gate actions, and snapshots."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import bpy  # type: ignore
except ImportError:  # pragma: no cover
    bpy = None

_LOGGER = logging.getLogger(__name__)
STAT_RECHECK_INTERVAL_SEC = 0.5


@dataclass
class _CacheEntry:
    mtime_ns: int
    size: int
    last_stat_monotonic: float
    data: dict[str, Any] | None


class JSONFileCache:
    """Caches parsed JSON files by (path, mtime_ns, size) with stat throttle for Blender draw()."""

    def __init__(self, stat_interval_sec: float = STAT_RECHECK_INTERVAL_SEC):
        self.stat_interval_sec = float(stat_interval_sec)
        self._entries: dict[Path, _CacheEntry] = {}
        self.read_count: int = 0

    def get(self, path: Path) -> dict[str, Any] | None:
        resolved = path.resolve()
        now = time.monotonic()
        entry = self._entries.get(resolved)
        if entry is not None and (now - entry.last_stat_monotonic) < self.stat_interval_sec:
            return entry.data

        try:
            st = resolved.stat()
        except FileNotFoundError:
            self._entries.pop(resolved, None)
            return None
        except OSError as exc:
            _LOGGER.warning("Cannot stat %s: %s", resolved, exc)
            return entry.data if entry is not None else None

        if entry is not None and entry.mtime_ns == st.st_mtime_ns and entry.size == st.st_size:
            entry.last_stat_monotonic = now
            return entry.data

        try:
            parsed = json.loads(resolved.read_text(encoding="utf-8"))
            self.read_count += 1
        except (OSError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Failed to parse %s: %s", resolved, exc)
            parsed = None

        self._entries[resolved] = _CacheEntry(
            mtime_ns=st.st_mtime_ns,
            size=st.st_size,
            last_stat_monotonic=now,
            data=parsed,
        )
        return parsed

    def invalidate(self, path: Path | None = None) -> None:
        if path is None:
            self._entries.clear()
        else:
            self._entries.pop(path.resolve(), None)


_UI_JSON_CACHE = JSONFileCache(stat_interval_sec=STAT_RECHECK_INTERVAL_SEC)


def _default_forge_dir() -> Path:
    if bpy is not None and bpy.data.filepath:
        return Path(bpy.data.filepath).resolve().parent / ".forge"
    return Path.cwd() / ".forge"


def update_approval_gate_decision(
    forge_dir: Path,
    decision: str,
) -> dict[str, Any]:
    """Atomically record an 'approved' or 'rejected' decision in .forge/approval_gate.json."""
    if decision not in ("approved", "rejected"):
        raise ValueError(f"Invalid gate decision: {decision!r}")

    gate_path = (forge_dir / "approval_gate.json").resolve()
    if not gate_path.is_file():
        raise FileNotFoundError(f"Approval gate file not found: {gate_path}")

    payload = json.loads(gate_path.read_text(encoding="utf-8"))
    payload["status"] = decision
    payload["decided_at"] = time.time()

    tmp = gate_path.parent / ".approval_gate.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(gate_path)
    _UI_JSON_CACHE.invalidate(gate_path)
    return payload


if bpy is not None:

    class OMNIFORGE_OT_create_snapshot(bpy.types.Operator):
        bl_idname = "omniforge.create_snapshot"
        bl_label = "Create Snapshot"
        bl_description = "Save an atomic compressed snapshot into .forge/snapshots/"

        def execute(self, context):
            from ..kernel.snapshot import SnapshotManager

            mgr = SnapshotManager(_default_forge_dir())
            rec = mgr.create_snapshot(label="manual_ui", bpy_mod=bpy)
            self.report({"INFO"}, f"Snapshot saved: {rec.snapshot_id}")
            return {"FINISHED"}


    class OMNIFORGE_OT_rollback_snapshot(bpy.types.Operator):
        bl_idname = "omniforge.rollback_snapshot"
        bl_label = "Rollback Latest Snapshot"
        bl_description = "Restore the most recent snapshot and purge orphan data-blocks"

        def execute(self, context):
            from ..kernel.snapshot import SnapshotManager

            mgr = SnapshotManager(_default_forge_dir())
            try:
                rec = mgr.rollback(bpy_mod=bpy)
            except FileNotFoundError as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}
            self.report({"INFO"}, f"Rolled back to: {rec.snapshot_id}")
            return {"FINISHED"}


    class OMNIFORGE_OT_purge_orphans(bpy.types.Operator):
        bl_idname = "omniforge.purge_orphans"
        bl_label = "Purge Orphans"
        bl_description = "Run Blender 5.3.1 recursive local orphans_purge"

        def execute(self, context):
            from ..compat.compat_53 import purge_orphans

            removed = purge_orphans(bpy_mod=bpy)
            self.report({"INFO"}, f"Purged {removed} orphan data-block(s)")
            return {"FINISHED"}


    class OMNIFORGE_OT_approve_gate(bpy.types.Operator):
        bl_idname = "omniforge.approve_gate"
        bl_label = "Approve Stage"
        bl_description = "Mark .forge/approval_gate.json as approved"

        def execute(self, context):
            try:
                update_approval_gate_decision(_default_forge_dir(), "approved")
            except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}
            self.report({"INFO"}, "Approval Gate marked as approved")
            return {"FINISHED"}


    class OMNIFORGE_OT_reject_gate(bpy.types.Operator):
        bl_idname = "omniforge.reject_gate"
        bl_label = "Reject Stage"
        bl_description = "Mark .forge/approval_gate.json as rejected"

        def execute(self, context):
            try:
                update_approval_gate_decision(_default_forge_dir(), "rejected")
            except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}
            self.report({"INFO"}, "Approval Gate marked as rejected")
            return {"FINISHED"}


    class OMNIFORGE_PT_main_panel(bpy.types.Panel):
        bl_label = "OmniForge"
        bl_idname = "OMNIFORGE_PT_main_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "OmniForge"

        def draw(self, context):
            layout = self.layout
            forge_dir = _default_forge_dir()

            col = layout.column(align=True)
            col.label(text="Kernel: Blender 5.3.1")
            col.operator("omniforge.create_snapshot", icon="FILE_TICK")
            col.operator("omniforge.rollback_snapshot", icon="LOOP_BACK")
            col.operator("omniforge.purge_orphans", icon="TRASH")

            forge_cols = [
                c.name for c in bpy.data.collections if c.name.startswith("forge::step::")
            ]
            box = layout.box()
            box.label(text=f"Step Collections ({len(forge_cols)})")
            for cname in forge_cols[:8]:
                box.label(text=cname, icon="OUTLINER_COLLECTION")

            jm = _UI_JSON_CACHE.get(forge_dir / "job_manifest.json")
            if jm and "summary" in jm:
                s = jm["summary"]
                jbox = layout.box()
                jbox.label(text="Job Manifest", icon="CONSOLE")
                jbox.label(text=f"Total: {s.get('total', 0)} | GPU Offload: {s.get('gpu_offload_count', 0)}")
                jbox.label(text=f"Parallel DAG: {s.get('parallel_dag', 0)} | Stateful: {s.get('sequential_stateful', 0)}")

            ag = _UI_JSON_CACHE.get(forge_dir / "approval_gate.json")
            if ag:
                abox = layout.box()
                abox.label(text=f"Approval Gate: {ag.get('status', 'UNKNOWN')}", icon="CHECKMARK")
                abox.label(text=f"Stage: {ag.get('stage_name', '-')}")
                row = abox.row(align=True)
                row.operator("omniforge.approve_gate", icon="CHECKMARK")
                row.operator("omniforge.reject_gate", icon="CANCEL")


    _CLASSES = (
        OMNIFORGE_OT_create_snapshot,
        OMNIFORGE_OT_rollback_snapshot,
        OMNIFORGE_OT_purge_orphans,
        OMNIFORGE_OT_approve_gate,
        OMNIFORGE_OT_reject_gate,
        OMNIFORGE_PT_main_panel,
    )
else:  # pragma: no cover
    _CLASSES = ()


def register() -> None:
    if bpy is None:
        return
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    if bpy is None:
        return
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
