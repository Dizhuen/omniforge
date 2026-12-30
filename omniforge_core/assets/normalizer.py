"""Asset normalizer and fail-closed .blend packer for Blender 5.3.1."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from ..compat.compat_53 import purge_orphans, save_atomic_compressed_blend
from ..kernel.asset_library import mark_collection_as_asset
from ..kernel.materials import deduplicate_materials
from ..qa.checks import compute_object_world_aabb

_SYSTEM_IMAGE_NAMES = frozenset({"Render Result", "Viewer Node"})
_SUPPORTED_EXTENSIONS = frozenset({".glb", ".gltf", ".blend"})


class AssetNormalizationError(RuntimeError):
    """Raised when an imported asset fails geometry, transform, or texture integrity checks."""


def _compute_collection_mesh_aabb(collection) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    min_co = [math.inf, math.inf, math.inf]
    max_co = [-math.inf, -math.inf, -math.inf]
    found = False

    for obj in list(collection.all_objects):
        is_inst = obj.type == "EMPTY" and obj.instance_type == "COLLECTION" and obj.instance_collection is not None
        if not ((obj.type == "MESH" and obj.data is not None) or is_inst):
            continue
        aabb = compute_object_world_aabb(obj)
        if aabb is None:
            continue
        found = True
        omin, omax = aabb
        for i in range(3):
            if omin[i] < min_co[i]:
                min_co[i] = omin[i]
            if omax[i] > max_co[i]:
                max_co[i] = omax[i]

    if not found or any(not math.isfinite(c) for c in min_co + max_co):
        raise AssetNormalizationError(
            f"Asset collection {collection.name!r} contains no valid finite mesh geometry"
        )
    return (
        (float(min_co[0]), float(min_co[1]), float(min_co[2])),
        (float(max_co[0]), float(max_co[1]), float(max_co[2])),
    )


def _validate_images_fail_closed(bpy_mod) -> int:
    """Fail closed if any non-system image in bpy.data.images has 0x0 dimensions."""
    valid_count = 0
    broken: list[str] = []
    for img in list(bpy_mod.data.images):
        if img.name in _SYSTEM_IMAGE_NAMES:
            continue
        w = int(img.size[0]) if len(img.size) >= 1 else 0
        h = int(img.size[1]) if len(img.size) >= 2 else 0
        if w <= 0 or h <= 0:
            broken.append(f"{img.name!r} (size={w}x{h}, filepath={img.filepath!r})")
        else:
            valid_count += 1
    if broken:
        raise AssetNormalizationError(
            f"Fail-closed image integrity check failed: broken/0x0 images detected: {', '.join(broken)}"
        )
    return valid_count


def normalize_and_pack_asset_blend(
    source_path: str | Path,
    output_blend_path: str | Path,
    *,
    asset_name: str,
    target_height_m: float | None = None,
    description: str = "",
    tags: Sequence[str] = ("omniforge", "cc0"),
    bpy_mod=None,
) -> dict[str, Any]:
    """Import a .glb/.gltf/.blend asset, normalize pivot & height, pack textures, and save compressed .blend.

    - Places all imported objects into collection ``asset::<asset_name>`` and marks it with ``asset_mark()``.
    - Aligns world-space XY center to ``(0, 0)`` and bottom ``min_z = 0.0``.
    - Optionally scales uniformly so total height equals ``target_height_m``.
    - Packs all external textures, runs ``deduplicate_materials()``, and fails closed with
      ``AssetNormalizationError`` if any non-system ``bpy.data.images`` entry is ``0x0``.
    - Saves atomically via ``save_atomic_compressed_blend``.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    from mathutils import Matrix  # type: ignore

    src = Path(source_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Asset source file not found: {src}")
    ext = src.suffix.lower()
    if ext not in _SUPPORTED_EXTENSIONS:
        raise AssetNormalizationError(
            f"Unsupported asset extension {ext!r}; expected one of {sorted(_SUPPORTED_EXTENSIONS)}"
        )

    clean_name = str(asset_name).strip()
    if not clean_name:
        raise AssetNormalizationError("asset_name must be non-empty")
    col_name = clean_name if clean_name.startswith("asset::") else f"asset::{clean_name}"

    bpy_mod.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy_mod.context.scene

    asset_col = bpy_mod.data.collections.new(col_name)
    scene.collection.children.link(asset_col)

    if ext in (".glb", ".gltf"):
        before_objs = set(bpy_mod.data.objects)
        bpy_mod.ops.import_scene.gltf(filepath=str(src))
        imported_objs = [o for o in list(bpy_mod.data.objects) if o not in before_objs]
        for obj in imported_objs:
            for prev_col in list(obj.users_collection):
                prev_col.objects.unlink(obj)
            asset_col.objects.link(obj)
    else:
        with bpy_mod.data.libraries.load(str(src), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        loaded_objs = [o for o in data_to.objects if o is not None]
        instanced_internal_objs: set[Any] = set()
        for obj in loaded_objs:
            if obj.type == "EMPTY" and obj.instance_type == "COLLECTION" and obj.instance_collection is not None:
                for child in obj.instance_collection.all_objects:
                    instanced_internal_objs.add(child)
        for obj in loaded_objs:
            if obj in instanced_internal_objs:
                continue
            asset_col.objects.link(obj)

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    omin, omax = _compute_collection_mesh_aabb(asset_col)
    cur_height = omax[2] - omin[2]
    scale_factor = 1.0
    if target_height_m is not None:
        th = float(target_height_m)
        if th <= 0.0:
            raise AssetNormalizationError(f"target_height_m must be > 0, got {th}")
        if cur_height <= 1e-6:
            raise AssetNormalizationError(
                f"Cannot scale flat/degenerate asset {col_name!r} (height={cur_height:.6f}m)"
            )
        scale_factor = th / cur_height

    cx = (omin[0] + omax[0]) * 0.5
    cy = (omin[1] + omax[1]) * 0.5
    min_z = omin[2]

    norm_mat = Matrix.Scale(scale_factor, 4) @ Matrix.Translation((-cx, -cy, -min_z))
    col_obj_set = set(asset_col.all_objects)
    for obj in list(asset_col.all_objects):
        if obj.parent is None or obj.parent not in col_obj_set:
            obj.matrix_world = norm_mat @ obj.matrix_world
        if obj.type == "MESH" and "forge_role" not in obj:
            obj["forge_role"] = "render_primary"

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    new_min, new_max = _compute_collection_mesh_aabb(asset_col)

    mark_collection_as_asset(asset_col, description=description, tags=tags)
    dedup_stats = deduplicate_materials(bpy_mod=bpy_mod)

    # Validate images before packing, then pack, then validate again (fail-closed)
    _validate_images_fail_closed(bpy_mod)
    try:
        bpy_mod.ops.file.pack_all()
    except RuntimeError as exc:
        raise AssetNormalizationError(f"Failed to pack asset textures: {exc}") from exc
    image_count = _validate_images_fail_closed(bpy_mod)

    purge_orphans(bpy_mod=bpy_mod)
    saved_path = save_atomic_compressed_blend(output_blend_path, bpy_mod=bpy_mod)

    return {
        "blend_path": str(saved_path),
        "collection_name": asset_col.name,
        "scale_factor": round(scale_factor, 6),
        "bounds_min": [round(c, 5) for c in new_min],
        "bounds_max": [round(c, 5) for c in new_max],
        "height_m": round(new_max[2] - new_min[2], 5),
        "material_dedup": dedup_stats,
        "image_count": image_count,
    }
