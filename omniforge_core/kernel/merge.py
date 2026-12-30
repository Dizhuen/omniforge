"""Append-only collection merger with strict step-isolation and orphans_purge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..compat.compat_53 import append_collection_from_blend, purge_orphans


@dataclass(frozen=True)
class MergeResult:
    step_id: str
    collection_name: str
    object_count: int
    replaced_previous: bool
    purged_orphans: int


def remove_step_collection(collection_name: str, bpy_mod=None) -> bool:
    """Remove an existing owned step collection and its local objects cleanly."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    col = bpy_mod.data.collections.get(collection_name)
    if col is None:
        return False

    # Unlink from any parent collections and scene root
    for parent in list(bpy_mod.data.collections):
        if col.name in parent.children:
            parent.children.unlink(col)
    for scene in list(bpy_mod.data.scenes):
        if col.name in scene.collection.children:
            scene.collection.children.unlink(col)

    # Remove objects that belong solely to this collection
    for obj in list(col.all_objects):
        if obj.users <= 1 or all(c == col for c in obj.users_collection):
            bpy_mod.data.objects.remove(obj, do_unlink=True)

    bpy_mod.data.collections.remove(col)
    return True


def merge_step_output(
    step_id: str,
    step_blend_path: str | Path,
    owned_collection_name: str,
    *,
    link: bool = False,
    bpy_mod=None,
) -> MergeResult:
    """Merge strictly the owned collection from an isolated step .blend into the scene.

    Foreign collections and objects in the main scene are never touched.
    If the step was previously merged, its prior owned collection is replaced
    and orphan data-blocks are purged via bpy.data.orphans_purge.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    replaced = remove_step_collection(owned_collection_name, bpy_mod=bpy_mod)
    if replaced:
        purge_orphans(bpy_mod=bpy_mod)

    loaded = append_collection_from_blend(
        blend_path=step_blend_path,
        collection_name=owned_collection_name,
        target_parent_collection=bpy_mod.context.scene.collection,
        link=link,
        bpy_mod=bpy_mod,
    )
    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()
    purged = purge_orphans(bpy_mod=bpy_mod)

    return MergeResult(
        step_id=step_id,
        collection_name=loaded.name,
        object_count=len(list(loaded.all_objects)),
        replaced_previous=replaced,
        purged_orphans=purged,
    )
