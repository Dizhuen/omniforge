"""Compact Scoped Object Diff Guard for target_refs scene mutations."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any, Iterable


def _norm_float(value: float, ndigits: int = 5) -> float:
    rounded = round(float(value), ndigits)
    return 0.0 if rounded == 0.0 else rounded


def _mesh_vertices_sha256(mesh) -> str:
    h = hashlib.sha256()
    pack = struct.Struct("<3d").pack
    for v in mesh.vertices:
        h.update(pack(_norm_float(v.co.x), _norm_float(v.co.y), _norm_float(v.co.z)))
    return h.hexdigest()


def compute_object_digest(obj) -> dict[str, Any]:
    """Compute a compact, deterministic digest for a single Blender object."""
    mat_flat = [_norm_float(val) for row in obj.matrix_world for val in row]
    mesh_info: dict[str, Any] | None = None
    if obj.type == "MESH" and obj.data is not None:
        mesh_info = {
            "verts": len(obj.data.vertices),
            "polys": len(obj.data.polygons),
            "verts_sha256": _mesh_vertices_sha256(obj.data),
        }
    mat_slots = [
        slot.material.name if slot.material is not None else None
        for slot in obj.material_slots
    ]
    return {
        "name": str(obj.name),
        "type": str(obj.type),
        "matrix_world": mat_flat,
        "mesh": mesh_info,
        "material_slots": mat_slots,
        "hide_render": bool(obj.hide_render),
    }


def capture_scene_digest(bpy_mod=None) -> dict[str, dict[str, Any]]:
    """Capture a compact object-level digest for every object in bpy.data.objects."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()
    return {str(obj.name): compute_object_digest(obj) for obj in bpy_mod.data.objects}


@dataclass(frozen=True)
class ScopedDiffReport:
    ok: bool
    error_code: str = ""
    mutated_targets: tuple[str, ...] = ()
    unchanged_targets: tuple[str, ...] = ()
    unauthorized_changed: tuple[str, ...] = ()
    unauthorized_deleted: tuple[str, ...] = ()
    unauthorized_added: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def evaluate_scoped_diff(
    before_digest: dict[str, dict[str, Any]],
    after_digest: dict[str, dict[str, Any]],
    *,
    target_refs: Iterable[str],
    allowed_new_objects: Iterable[str] = (),
) -> ScopedDiffReport:
    """Verify that no object outside target_refs (and allowed_new_objects) was modified or deleted."""
    targets = tuple(str(t) for t in target_refs)
    target_set = set(targets)
    allowed_new_set = set(str(n) for n in allowed_new_objects)

    mutated_targets: list[str] = []
    unauthorized_changed: list[str] = []
    unauthorized_deleted: list[str] = []
    unauthorized_added: list[str] = []

    for name, before_obj in sorted(before_digest.items()):
        if name not in after_digest:
            if name in target_set:
                mutated_targets.append(name)
            elif name not in allowed_new_set:
                unauthorized_deleted.append(name)
        elif after_digest[name] != before_obj:
            if name in target_set:
                mutated_targets.append(name)
            elif name not in allowed_new_set:
                unauthorized_changed.append(name)

    for name in sorted(after_digest.keys()):
        if name not in before_digest and name not in target_set and name not in allowed_new_set:
            unauthorized_added.append(name)

    mutated_set = set(mutated_targets)
    unchanged_targets = tuple(t for t in targets if t not in mutated_set)

    errors: list[str] = []
    if unauthorized_changed:
        errors.append(f"UNAUTHORIZED_MUTATION: modified object(s) outside target_refs: {unauthorized_changed}")
    if unauthorized_deleted:
        errors.append(f"UNAUTHORIZED_MUTATION: deleted object(s) outside target_refs: {unauthorized_deleted}")
    if unauthorized_added:
        errors.append(f"UNAUTHORIZED_MUTATION: added object(s) outside target_refs/owned_collection: {unauthorized_added}")

    if errors:
        return ScopedDiffReport(
            ok=False,
            error_code="UNAUTHORIZED_MUTATION",
            mutated_targets=tuple(mutated_targets),
            unchanged_targets=unchanged_targets,
            unauthorized_changed=tuple(unauthorized_changed),
            unauthorized_deleted=tuple(unauthorized_deleted),
            unauthorized_added=tuple(unauthorized_added),
            errors=tuple(errors),
        )

    return ScopedDiffReport(
        ok=True,
        error_code="",
        mutated_targets=tuple(mutated_targets),
        unchanged_targets=unchanged_targets,
        unauthorized_changed=(),
        unauthorized_deleted=(),
        unauthorized_added=(),
        errors=(),
    )
