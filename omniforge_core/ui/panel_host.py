"""Blender 5.3.1 UI panel for snapshots, rollback, job_manifest routing, and Approval Gate status."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import bpy  # type: ignore
except ImportError:  # pragma: no cover
    bpy = None


def _default_forge_dir() -> Path:
    if bpy is not None and bpy.data.filepath:
        return Path(bpy.data.filepath).resolve().parent / ".forge"
    return Path.cwd() / ".forge"


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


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
            col.label(text="Kernel: Blender 5.3.1 (Phase 2)")
            col.operator("omniforge.create_snapshot", icon="FILE_TICK")
            col.operator("omniforge.rollback_snapshot", icon="LOOP_BACK")
            col.operator("omniforge.purge_orphans", icon="TRASH")

            # Step Collections
            forge_cols = [
                c.name for c in bpy.data.collections if c.name.startswith("forge::step::")
            ]
            box = layout.box()
            box.label(text=f"Step Collections ({len(forge_cols)})")
            for cname in forge_cols[:8]:
                box.label(text=cname, icon="OUTLINER_COLLECTION")

            # Job Manifest Routing Summary
            jm = _read_json_safe(forge_dir / "job_manifest.json")
            if jm and "summary" in jm:
                s = jm["summary"]
                jbox = layout.box()
                jbox.label(text="Job Manifest", icon="CONSOLE")
                jbox.label(text=f"Total: {s.get('total', 0)} | GPU Offload: {s.get('gpu_offload_count', 0)}")
                jbox.label(text=f"Parallel DAG: {s.get('parallel_dag', 0)} | Stateful: {s.get('sequential_stateful', 0)}")

            # Approval Gate Status
            ag = _read_json_safe(forge_dir / "approval_gate.json")
            if ag:
                abox = layout.box()
                abox.label(text=f"Approval Gate: {ag.get('status', 'UNKNOWN')}", icon="CHECKMARK")
                abox.label(text=f"Stage: {ag.get('stage_name', '-')}")


    _CLASSES = (
        OMNIFORGE_OT_create_snapshot,
        OMNIFORGE_OT_rollback_snapshot,
        OMNIFORGE_OT_purge_orphans,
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
