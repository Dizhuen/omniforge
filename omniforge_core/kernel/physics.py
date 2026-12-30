"""Headless Blender 5.3.1 physics simulation helpers (Cloth simulation & mesh freeze)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class ClothSimResult:
    object_name: str
    frame_start: int
    frame_end: int
    vertex_count: int
    verts_start: tuple[tuple[float, float, float], ...]
    verts_end: tuple[tuple[float, float, float], ...]
    mean_displacement_m: float
    max_displacement_m: float
    has_nan: bool
    frozen: bool


def _extract_evaluated_world_verts(obj, depsgraph) -> list[tuple[float, float, float]]:
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    try:
        wmat = eval_obj.matrix_world
        verts: list[tuple[float, float, float]] = []
        for v in eval_mesh.vertices:
            wco = wmat @ v.co
            verts.append((float(wco.x), float(wco.y), float(wco.z)))
        return verts
    finally:
        eval_obj.to_mesh_clear()


def simulate_cloth_and_freeze(
    obj,
    *,
    frame_start: int = 1,
    frame_end: int = 20,
    collision_objs: Iterable[Any] | None = None,
    quality: int = 5,
    pressure: float = 0.0,
    freeze_mesh: bool = True,
    bpy_mod=None,
) -> ClothSimResult:
    """Run headless Cloth simulation via scene.frame_set + depsgraph.update and optionally freeze the mesh.

    Does not invoke GUI-dependent bpy.ops.ptcache.* operators, so it runs deterministically
    in headless bpy==5.3.1 worker processes.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if obj is None or obj.type != "MESH" or obj.data is None:
        raise ValueError("simulate_cloth_and_freeze requires a MESH object")
    if frame_end <= frame_start:
        raise ValueError(f"frame_end ({frame_end}) must be > frame_start ({frame_start})")

    scene = bpy_mod.context.scene
    prev_frame = int(scene.frame_current)
    prev_start = int(scene.frame_start)
    prev_end = int(scene.frame_end)

    # Ensure collision objects have a COLLISION modifier
    for col_obj in collision_objs or ():
        if col_obj is None or col_obj.type != "MESH":
            continue
        has_col = any(m.type == "COLLISION" for m in col_obj.modifiers)
        if not has_col:
            col_obj.modifiers.new(name="OmniForgeCollision", type="COLLISION")

    # Add or reuse CLOTH modifier
    cloth_mod = next((m for m in obj.modifiers if m.type == "CLOTH"), None)
    if cloth_mod is None:
        cloth_mod = obj.modifiers.new(name="OmniForgeCloth", type="CLOTH")

    cloth_mod.settings.quality = max(1, int(quality))
    if abs(float(pressure)) > 0.0:
        cloth_mod.settings.use_pressure = True
        cloth_mod.settings.uniform_pressure_force = float(pressure)
    cloth_mod.point_cache.frame_start = int(frame_start)
    cloth_mod.point_cache.frame_end = int(frame_end)

    try:
        scene.frame_start = int(frame_start)
        scene.frame_end = int(frame_end)
        depsgraph = bpy_mod.context.evaluated_depsgraph_get()

        scene.frame_set(int(frame_start))
        depsgraph.update()
        verts_start = _extract_evaluated_world_verts(obj, depsgraph)

        for frame in range(int(frame_start) + 1, int(frame_end) + 1):
            scene.frame_set(frame)
            depsgraph.update()

        verts_end = _extract_evaluated_world_verts(obj, depsgraph)

        has_nan = False
        dists: list[float] = []
        for va, vb in zip(verts_start, verts_end):
            if not (all(math.isfinite(c) for c in va) and all(math.isfinite(c) for c in vb)):
                has_nan = True
                continue
            dists.append(math.dist(va, vb))

        mean_disp = (sum(dists) / len(dists)) if dists else 0.0
        max_disp = max(dists) if dists else 0.0

        frozen = False
        if freeze_mesh and not has_nan:
            eval_obj = obj.evaluated_get(depsgraph)
            baked_mesh = bpy_mod.data.meshes.new_from_object(
                eval_obj,
                preserve_all_data_layers=True,
                depsgraph=depsgraph,
            )
            old_mesh = obj.data
            baked_mesh.name = f"{old_mesh.name}_cloth_baked"
            obj.data = baked_mesh
            obj.modifiers.remove(cloth_mod)
            if old_mesh.users == 0:
                bpy_mod.data.meshes.remove(old_mesh)
            frozen = True
    finally:
        scene.frame_start = prev_start
        scene.frame_end = prev_end
        scene.frame_set(prev_frame)

    return ClothSimResult(
        object_name=str(obj.name),
        frame_start=int(frame_start),
        frame_end=int(frame_end),
        vertex_count=len(verts_end),
        verts_start=tuple(verts_start),
        verts_end=tuple(verts_end),
        mean_displacement_m=round(mean_disp, 6),
        max_displacement_m=round(max_disp, 6),
        has_nan=has_nan,
        frozen=frozen,
    )
