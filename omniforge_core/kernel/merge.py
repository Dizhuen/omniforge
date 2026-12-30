"""Append-only collection merger with strict step-isolation, World transfer, and orphans_purge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..compat.compat_53 import append_collection_from_blend, purge_orphans
from .materials import deduplicate_materials


@dataclass(frozen=True)
class MergeResult:
    step_id: str
    collection_name: str
    object_count: int
    replaced_previous: bool
    purged_orphans: int
    world_name: str | None = None


def _append_world_from_blend(
    blend_path: str | Path,
    world_name: str,
    *,
    link: bool = False,
    bpy_mod=None,
):
    """Append a named World data-block from a step .blend and assign it to the active scene."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    src = Path(blend_path).resolve()
    if not src.is_file():
        return None

    # Remove any prior local World with the same name to prevent .001 duplicates
    existing = bpy_mod.data.worlds.get(world_name)
    if existing is not None:
        for sc in list(bpy_mod.data.scenes):
            if sc.world == existing:
                sc.world = None
        bpy_mod.data.worlds.remove(existing)

    with bpy_mod.data.libraries.load(str(src), link=link) as (data_from, data_to):
        if world_name not in data_from.worlds:
            return None
        data_to.worlds = [world_name]

    loaded_world = data_to.worlds[0] if data_to.worlds else None
    if loaded_world is not None:
        bpy_mod.context.scene.world = loaded_world
    return loaded_world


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
    """Merge strictly the owned collection (and optional tagged World/exposure) from an isolated step .blend.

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

    transferred_world_name: str | None = None
    world_tag = loaded.get("forge_world_name")
    if isinstance(world_tag, str) and world_tag.strip():
        loaded_world = _append_world_from_blend(
            step_blend_path,
            world_tag.strip(),
            link=link,
            bpy_mod=bpy_mod,
        )
        if loaded_world is not None:
            transferred_world_name = loaded_world.name

    exposure_tag = loaded.get("forge_exposure")
    if exposure_tag is not None and hasattr(bpy_mod.context.scene, "view_settings"):
        bpy_mod.context.scene.view_settings.exposure = float(exposure_tag)

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    dedup_stats = deduplicate_materials(bpy_mod=bpy_mod)
    purged = int(dedup_stats["purged_orphans"]) + purge_orphans(bpy_mod=bpy_mod)

    return MergeResult(
        step_id=step_id,
        collection_name=loaded.name,
        object_count=len(list(loaded.all_objects)),
        replaced_previous=replaced,
        purged_orphans=purged,
        world_name=transferred_world_name,
    )
