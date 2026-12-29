"""Asset Library kitbashing helpers for Blender 5.3.1."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..compat.compat_53 import purge_orphans, save_atomic_compressed_blend


def mark_collection_as_asset(
    collection,
    *,
    description: str = "",
    tags: Sequence[str] = ("omniforge",),
) -> None:
    """Mark a collection as a reusable Blender Asset with metadata tags."""
    collection.asset_mark()
    if collection.asset_data is not None:
        if description:
            collection.asset_data.description = description
        existing = {t.name for t in collection.asset_data.tags}
        for tag in tags:
            if tag not in existing:
                collection.asset_data.tags.new(tag)


def save_asset_library_blend(
    target_blend: str | Path,
    bpy_mod=None,
) -> Path:
    """Persist marked asset collections into a compressed .blend asset library."""
    purge_orphans(bpy_mod=bpy_mod)
    return save_atomic_compressed_blend(target_blend, bpy_mod=bpy_mod)


def kitbash_collection_from_library(
    library_blend: str | Path,
    asset_collection_name: str,
    target_collection,
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_z_rad: float = 0.0,
    scale: float = 1.0,
    instance_name: str | None = None,
    bpy_mod=None,
):
    """Append a modular asset collection from a .blend library and place it via an Empty/Collection instance or copied objects."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    src = Path(library_blend).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Asset library .blend not found: {src}")

    with bpy_mod.data.libraries.load(str(src), link=False) as (data_from, data_to):
        if asset_collection_name not in data_from.collections:
            raise KeyError(
                f"Asset collection {asset_collection_name!r} not in {src.name}; "
                f"available={list(data_from.collections)}"
            )
        data_to.collections = [asset_collection_name]

    loaded_col = data_to.collections[0]
    placed_objects = []
    prefix = instance_name or asset_collection_name

    for idx, obj in enumerate(list(loaded_col.all_objects)):
        obj.name = f"{prefix}_{idx}_{obj.name}"
        obj.location = (
            obj.location.x * scale + location[0],
            obj.location.y * scale + location[1],
            obj.location.z * scale + location[2],
        )
        obj.rotation_euler.z += float(rotation_z_rad)
        obj.scale = (
            obj.scale.x * scale,
            obj.scale.y * scale,
            obj.scale.z * scale,
        )
        if obj.name not in target_collection.objects:
            target_collection.objects.link(obj)
        placed_objects.append(obj)

    # Remove the temporary imported container collection (objects now live in target_collection)
    bpy_mod.data.collections.remove(loaded_col)
    return placed_objects
