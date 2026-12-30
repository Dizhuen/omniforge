"""Blender 5.3.1 UI panel with mtime-cached JSON reads, Stage-Gate progress, playbook selector, and Approval Gate."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..kernel.playbooks import DEFAULT_PLAYBOOKS_DIR, STAGE_ORDER, select_playbook

try:
    import bpy  # type: ignore
except ImportError:  # pragma: no cover
    bpy = None

_LOGGER = logging.getLogger(__name__)
STAT_RECHECK_INTERVAL_SEC = 0.5

PLAYBOOK_ENUM_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("environment_modular", "Modular Environment", "City blocks, streets, and exterior modular environments"),
    ("hero_prop", "Hero Prop", "Detailed standalone hero assets and studio lookdev"),
    ("parametric_cad", "Parametric CAD", "Manifold printable mechanical parts and enclosures"),
    ("default_5stage", "Default 5-Stage", "Baseline 5-stage 3D production pipeline"),
)


@dataclass
class _CacheEntry:
    mtime_ns: int
    size: int
    last_stat_monotonic: float
    data: dict[str, Any] | None
    missing: bool = False


class JSONFileCache:
    """Caches parsed JSON files (and negative FileNotFoundError hits) with stat throttle for Blender draw()."""

    def __init__(self, stat_interval_sec: float = STAT_RECHECK_INTERVAL_SEC):
        self.stat_interval_sec = float(stat_interval_sec)
        self._entries: dict[Path, _CacheEntry] = {}
        self.read_count: int = 0
        self.stat_count: int = 0

    def get(self, path: Path) -> dict[str, Any] | None:
        resolved = path.resolve()
        now = time.monotonic()
        entry = self._entries.get(resolved)
        if entry is not None and (now - entry.last_stat_monotonic) < self.stat_interval_sec:
            return entry.data

        self.stat_count += 1
        try:
            st = resolved.stat()
        except FileNotFoundError:
            self._entries[resolved] = _CacheEntry(
                mtime_ns=-1,
                size=-1,
                last_stat_monotonic=now,
                data=None,
                missing=True,
            )
            return None
        except OSError as exc:
            _LOGGER.warning("Cannot stat %s: %s", resolved, exc)
            return entry.data if entry is not None else None

        if (
            entry is not None
            and not entry.missing
            and entry.mtime_ns == st.st_mtime_ns
            and entry.size == st.st_size
        ):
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
            missing=False,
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


def apply_playbook_to_session(
    forge_dir: Path,
    playbook_id: str,
) -> dict[str, Any]:
    """Atomically initialize or update .forge/session.json with the selected playbook and clear UI cache."""
    fdir = Path(forge_dir).resolve()
    fdir.mkdir(parents=True, exist_ok=True)
    pb = select_playbook("", explicit_id=str(playbook_id), playbooks_dir=DEFAULT_PLAYBOOKS_DIR)

    session_path = fdir / "session.json"
    if session_path.is_file():
        payload = json.loads(session_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            payload = {}
    else:
        payload = {
            "schema_version": "1.0",
            "workspace": str(fdir.parent),
            "forge_dir": str(fdir),
            "task": "",
            "created_at": time.time(),
            "active_blend": None,
        }

    payload["playbook_id"] = pb.id
    payload["playbook_name"] = pb.name
    payload["playbook_description"] = pb.description
    payload["updated_at"] = time.time()

    tmp = fdir / ".session.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(session_path)
    _UI_JSON_CACHE.invalidate()
    return payload


def update_approval_gate_decision(
    forge_dir: Path,
    decision: str,
    *,
    note: str | None = None,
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
    if note is not None:
        payload["note"] = str(note)

    tmp = gate_path.parent / ".approval_gate.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(gate_path)
    _UI_JSON_CACHE.invalidate(gate_path)
    return payload


def _stage_status_icon(status: str, is_current: bool) -> str:
    if status == "PASSED":
        return "CHECKMARK"
    if status == "FAILED":
        return "ERROR"
    if is_current:
        return "PLAY"
    return "TIME"


def draw_omniforge_panel(layout, context, *, forge_dir: Path | None = None) -> None:
    """Shared panel layout renderer (callable from OMNIFORGE_PT_main_panel.draw and tests)."""
    fdir = forge_dir or _default_forge_dir()

    col = layout.column(align=True)
    col.label(text="Kernel: Blender 5.3.1")
    scene = getattr(context, "scene", None)
    if scene is not None and hasattr(scene, "omniforge_playbook_id"):
        col.prop(scene, "omniforge_playbook_id", text="Playbook")
        col.operator("omniforge.apply_playbook", icon="CHECKMARK")

    col.operator("omniforge.create_snapshot", icon="FILE_TICK")
    col.operator("omniforge.rollback_snapshot", icon="LOOP_BACK")
    col.operator("omniforge.purge_orphans", icon="TRASH")
    col.operator("omniforge.inspect_scene", icon="RENDER_STILL")

    sg = _UI_JSON_CACHE.get(fdir / "stage_gate_state.json")
    if sg and isinstance(sg.get("stage_statuses"), dict):
        sbox = layout.box()
        sbox.label(text=f"Stage-Gate ({sg.get('playbook_id', '-')})", icon="SEQUENCE")
        cur_stage = sg.get("current_stage", "")
        statuses = sg["stage_statuses"]
        for st_name in STAGE_ORDER:
            st_val = str(statuses.get(st_name, "PENDING"))
            sbox.label(
                text=f"{st_name}: {st_val}",
                icon=_stage_status_icon(st_val, st_name == cur_stage),
            )

    if bpy is not None:
        forge_cols = [
            c.name for c in bpy.data.collections if c.name.startswith("forge::step::")
        ]
        box = layout.box()
        box.label(text=f"Step Collections ({len(forge_cols)})")
        for cname in forge_cols[:8]:
            box.label(text=cname, icon="OUTLINER_COLLECTION")

    jm = _UI_JSON_CACHE.get(fdir / "job_manifest.json")
    if jm and "summary" in jm:
        s = jm["summary"]
        jbox = layout.box()
        jbox.label(text="Job Manifest", icon="CONSOLE")
        jbox.label(text=f"Total: {s.get('total', 0)} | GPU Offload: {s.get('gpu_offload_count', 0)}")
        jbox.label(text=f"Parallel DAG: {s.get('parallel_dag', 0)} | Stateful: {s.get('sequential_stateful', 0)}")

    ag = _UI_JSON_CACHE.get(fdir / "approval_gate.json")
    if ag:
        abox = layout.box()
        abox.label(text=f"Approval Gate: {ag.get('status', 'UNKNOWN')}", icon="CHECKMARK")
        abox.label(text=f"Stage: {ag.get('stage_name', '-')}")
        row = abox.row(align=True)
        row.operator("omniforge.approve_gate", icon="CHECKMARK")
        row.operator("omniforge.reject_gate", icon="CANCEL")


if bpy is not None:

    class OMNIFORGE_OT_apply_playbook(bpy.types.Operator):
        bl_idname = "omniforge.apply_playbook"
        bl_label = "Apply Playbook"
        bl_description = "Initialize or update .forge/session.json with the selected playbook"

        def execute(self, context):
            scene = getattr(context, "scene", None)
            pb_id = getattr(scene, "omniforge_playbook_id", None) if scene is not None else None
            if not pb_id:
                self.report({"WARNING"}, "No playbook selected on active Scene")
                return {"CANCELLED"}
            try:
                payload = apply_playbook_to_session(_default_forge_dir(), str(pb_id))
            except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}
            self.report({"INFO"}, f"Applied playbook: {payload['playbook_id']}")
            return {"FINISHED"}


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


    class OMNIFORGE_OT_inspect_scene(bpy.types.Operator):
        bl_idname = "omniforge.inspect_scene"
        bl_label = "Inspect Scene"
        bl_description = "Run a fast render_inspect preview into .forge/exports/gui_inspect/"

        def execute(self, context):
            from ..qa.render_inspect import render_inspect

            out_dir = _default_forge_dir() / "exports" / "gui_inspect"
            res = render_inspect(
                out_dir,
                mode="hero_shot",
                engine="BLENDER_WORKBENCH",
                resolution=(256, 256),
                bpy_mod=bpy,
            )
            self.report({"INFO"}, f"Rendered {len(res.image_paths)} inspection view(s) to {out_dir}")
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
            draw_omniforge_panel(self.layout, context)


    _CLASSES = (
        OMNIFORGE_OT_apply_playbook,
        OMNIFORGE_OT_create_snapshot,
        OMNIFORGE_OT_rollback_snapshot,
        OMNIFORGE_OT_purge_orphans,
        OMNIFORGE_OT_inspect_scene,
        OMNIFORGE_OT_approve_gate,
        OMNIFORGE_OT_reject_gate,
        OMNIFORGE_PT_main_panel,
    )
else:  # pragma: no cover
    _CLASSES = ()


def register() -> None:
    if bpy is None:
        return
    if not hasattr(bpy.types.Scene, "omniforge_playbook_id"):
        bpy.types.Scene.omniforge_playbook_id = bpy.props.EnumProperty(
            name="Active Playbook",
            description="Select the active OmniForge Stage-Gate playbook",
            items=PLAYBOOK_ENUM_ITEMS,
            default="environment_modular",
        )
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    if bpy is None:
        return
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    if hasattr(bpy.types.Scene, "omniforge_playbook_id"):
        del bpy.types.Scene.omniforge_playbook_id
