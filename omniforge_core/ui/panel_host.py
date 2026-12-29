"""Minimal Blender 5.3.1 UI panel for launching steps, snapshots, and rollback."""

from __future__ import annotations

from pathlib import Path

try:
    import bpy  # type: ignore
except ImportError:  # pragma: no cover
    bpy = None


def _default_forge_dir() -> Path:
    if bpy is not None and bpy.data.filepath:
        return Path(bpy.data.filepath).resolve().parent / ".forge"
    return Path.cwd() / ".forge"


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


    class OMNIFORGE_PT_main_panel(bpy.types.Panel):
        bl_label = "OmniForge"
        bl_idname = "OMNIFORGE_PT_main_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "OmniForge"

        def draw(self, context):
            layout = self.layout
            col = layout.column(align=True)
            col.label(text="Kernel: Blender 5.3.1")
            col.operator("omniforge.create_snapshot", icon="FILE_TICK")
            col.operator("omniforge.rollback_snapshot", icon="LOOP_BACK")

            forge_cols = [
                c.name for c in bpy.data.collections if c.name.startswith("forge::step::")
            ]
            box = layout.box()
            box.label(text=f"Step Collections ({len(forge_cols)})")
            for cname in forge_cols[:8]:
                box.label(text=cname, icon="OUTLINER_COLLECTION")


    _CLASSES = (
        OMNIFORGE_OT_create_snapshot,
        OMNIFORGE_OT_rollback_snapshot,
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
