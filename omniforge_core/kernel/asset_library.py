"""Asset Library marking and true Collection Instancing / kitbashing for Blender 5.3.1."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..compat.compat_53 import purge_orphans, save_atomic_compressed_blend
from .materials import deduplicate_materials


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


def _load_or_reuse_asset_collection(
    library_blend: str | Path,
    asset_collection_name: str,
    *,
    bpy_mod,
):
    """Load an asset collection from .blend once and reuse it on subsequent placements."""
    existing = bpy_mod.data.collections.get(asset_collection_name)
    if existing is not None:
        return existing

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
    deduplicate_materials(bpy_mod=bpy_mod)
    return loaded_col


def kitbash_collection_from_library(
    library_blend: str | Path,
    asset_collection_name: str,
    target_collection,
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_z_rad: float = 0.0,
    scale: float = 1.0,
    instance_name: str | None = None,
    realize: bool = False,
    bpy_mod=None,
):
    """Place a modular asset collection from a .blend library into target_collection.

    - Default (`realize=False`): true Collection Instancing. Loads the source collection
      once (zero mesh/material duplication across placements) and creates an Empty object
      with `instance_type = 'COLLECTION'` and `instance_collection = source_col`.
    - Realized mode (`realize=True`): duplicates child objects into `target_collection`
      and transforms them via a single parent pivot matrix
      `T(location) @ Rz(rotation_z_rad) @ S(scale) @ obj.matrix_world`, preserving
      strict relative geometry and inter-part distances.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    from mathutils import Matrix  # type: ignore

    source_col = _load_or_reuse_asset_collection(
        library_blend=library_blend,
        asset_collection_name=asset_collection_name,
        bpy_mod=bpy_mod,
    )
    prefix = instance_name or asset_collection_name

    if not realize:
        inst_obj = bpy_mod.data.objects.new(prefix, None)
        inst_obj.instance_type = "COLLECTION"
        inst_obj.instance_collection = source_col
        inst_obj.location = (float(location[0]), float(location[1]), float(location[2]))
        inst_obj.rotation_euler = (0.0, 0.0, float(rotation_z_rad))
        inst_obj.scale = (float(scale), float(scale), float(scale))
        inst_obj["forge_role"] = "render_primary"
        inst_obj["forge_owner"] = target_collection.name
        target_collection.objects.link(inst_obj)
        return [inst_obj]

    pivot_mat = (
        Matrix.Translation((float(location[0]), float(location[1]), float(location[2])))
        @ Matrix.Rotation(float(rotation_z_rad), 4, "Z")
        @ Matrix.Scale(float(scale), 4)
    )

    placed_objects = []
    for idx, src_obj in enumerate(list(source_col.all_objects)):
        dup = src_obj.copy()
        dup.name = f"{prefix}_{idx}_{src_obj.name}"
        dup.matrix_world = pivot_mat @ src_obj.matrix_world
        dup["forge_owner"] = target_collection.name
        if "forge_role" not in dup:
            dup["forge_role"] = "render_primary"
        target_collection.objects.link(dup)
        placed_objects.append(dup)

    return placed_objects
