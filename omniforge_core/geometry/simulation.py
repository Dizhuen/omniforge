"""Universal headless Blender 5.3.1 Rigid Body and Soft Body simulation helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class RigidBodySimResult:
    active_objects: tuple[str, ...]
    passive_objects: tuple[str, ...]
    frame_start: int
    frame_end: int
    start_positions: dict[str, tuple[float, float, float]]
    end_positions: dict[str, tuple[float, float, float]]
    mean_displacement_m: float
    max_displacement_m: float
    has_nan: bool
    frozen: bool


@dataclass(frozen=True)
class SoftBodySimResult:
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


def _extract_evaluated_world_verts(obj: Any, depsgraph: Any) -> list[tuple[float, float, float]]:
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


def _matrix_is_finite(mat: Any) -> bool:
    for row in mat:
        for val in row:
            if not math.isfinite(float(val)):
                return False
    return True


def _ensure_rigid_body(
    obj: Any,
    rb_type: str,
    *,
    collision_shape: str,
    friction: float,
    restitution: float,
    bpy_mod: Any,
) -> bool:
    """Attach a rigid_body to obj if absent and configure parameters. Returns True if newly added."""
    added = False
    if obj.rigid_body is None:
        with bpy_mod.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
            bpy_mod.ops.rigidbody.object_add(type=rb_type)
        added = True
    rb = obj.rigid_body
    rb.type = rb_type
    rb.collision_shape = str(collision_shape)
    rb.friction = float(friction)
    rb.restitution = float(restitution)
    return added


def _remove_rigid_body(obj: Any, bpy_mod: Any) -> None:
    if obj.rigid_body is not None:
        with bpy_mod.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
            bpy_mod.ops.rigidbody.object_remove()


def simulate_rigid_body_and_freeze(
    active_objs: Iterable[Any],
    *,
    passive_objs: Iterable[Any] = (),
    frame_start: int = 1,
    frame_end: int = 40,
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
    collision_shape: str = "CONVEX_HULL",
    friction: float = 0.5,
    restitution: float = 0.1,
    substeps_per_frame: int = 10,
    freeze_transforms: bool = True,
    bpy_mod: Any = None,
) -> RigidBodySimResult:
    """Run headless Rigid Body simulation via scene.frame_set + depsgraph.update and optionally freeze transforms.

    Does not invoke GUI-dependent ``bpy.ops.ptcache.*`` operators, so it runs deterministically
    in headless ``bpy==5.3.1`` worker processes.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    actives = [o for o in active_objs if o is not None and getattr(o, "type", None) == "MESH" and o.data is not None]
    if not actives:
        raise ValueError("simulate_rigid_body_and_freeze requires at least one MESH object in active_objs")
    active_set = {id(o) for o in actives}
    passives = [
        o
        for o in passive_objs
        if o is not None and getattr(o, "type", None) == "MESH" and o.data is not None and id(o) not in active_set
    ]

    if int(frame_end) <= int(frame_start):
        raise ValueError(f"frame_end ({frame_end}) must be > frame_start ({frame_start})")
    if len(gravity) != 3 or not all(math.isfinite(float(g)) for g in gravity):
        raise ValueError(f"gravity must be a finite 3-tuple, got {gravity!r}")

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()
    scene = bpy_mod.context.scene
    prev_frame = int(scene.frame_current)
    prev_start = int(scene.frame_start)
    prev_end = int(scene.frame_end)
    prev_use_gravity = bool(scene.use_gravity)
    prev_gravity = (float(scene.gravity[0]), float(scene.gravity[1]), float(scene.gravity[2]))

    if scene.rigidbody_world is None:
        bpy_mod.ops.rigidbody.world_add()
    rbw = scene.rigidbody_world
    rbw.substeps_per_frame = max(1, int(substeps_per_frame))
    if rbw.point_cache is not None:
        rbw.point_cache.frame_start = int(frame_start)
        rbw.point_cache.frame_end = int(frame_end)

    added_passives: list[Any] = []
    for p_obj in passives:
        if _ensure_rigid_body(
            p_obj,
            "PASSIVE",
            collision_shape=collision_shape,
            friction=friction,
            restitution=restitution,
            bpy_mod=bpy_mod,
        ):
            added_passives.append(p_obj)

    for a_obj in actives:
        _ensure_rigid_body(
            a_obj,
            "ACTIVE",
            collision_shape=collision_shape,
            friction=friction,
            restitution=restitution,
            bpy_mod=bpy_mod,
        )

    start_positions: dict[str, tuple[float, float, float]] = {}
    end_positions: dict[str, tuple[float, float, float]] = {}
    final_matrices: dict[str, Any] = {}
    has_nan = False
    frozen = False

    try:
        scene.use_gravity = True
        scene.gravity = (float(gravity[0]), float(gravity[1]), float(gravity[2]))
        scene.frame_start = int(frame_start)
        scene.frame_end = int(frame_end)

        scene.frame_set(int(frame_start))
        depsgraph = bpy_mod.context.evaluated_depsgraph_get()
        depsgraph.update()

        for a_obj in actives:
            eval_obj = a_obj.evaluated_get(depsgraph)
            t = eval_obj.matrix_world.translation
            pos = (float(t.x), float(t.y), float(t.z))
            if not all(math.isfinite(c) for c in pos):
                has_nan = True
            start_positions[str(a_obj.name)] = pos

        for frame in range(int(frame_start) + 1, int(frame_end) + 1):
            scene.frame_set(frame)
            depsgraph = bpy_mod.context.evaluated_depsgraph_get()
            depsgraph.update()

        depsgraph = bpy_mod.context.evaluated_depsgraph_get()
        for a_obj in actives:
            eval_obj = a_obj.evaluated_get(depsgraph)
            mw = eval_obj.matrix_world.copy()
            if not _matrix_is_finite(mw):
                has_nan = True
            t = mw.translation
            end_positions[str(a_obj.name)] = (float(t.x), float(t.y), float(t.z))
            final_matrices[str(a_obj.name)] = mw

        if freeze_transforms and not has_nan:
            for a_obj in actives:
                mw = final_matrices[str(a_obj.name)]
                _remove_rigid_body(a_obj, bpy_mod)
                a_obj.matrix_world = mw
            for p_obj in added_passives:
                _remove_rigid_body(p_obj, bpy_mod)
            if getattr(bpy_mod.context, "view_layer", None) is not None:
                bpy_mod.context.view_layer.update()
            frozen = True
    finally:
        scene.use_gravity = prev_use_gravity
        scene.gravity = prev_gravity
        scene.frame_start = prev_start
        scene.frame_end = prev_end
        scene.frame_set(prev_frame)

    dists: list[float] = []
    for name in start_positions:
        p0 = start_positions[name]
        p1 = end_positions[name]
        if all(math.isfinite(c) for c in p0) and all(math.isfinite(c) for c in p1):
            dists.append(math.dist(p0, p1))
        else:
            has_nan = True

    mean_disp = (sum(dists) / len(dists)) if dists else 0.0
    max_disp = max(dists) if dists else 0.0

    return RigidBodySimResult(
        active_objects=tuple(str(o.name) for o in actives),
        passive_objects=tuple(str(o.name) for o in passives),
        frame_start=int(frame_start),
        frame_end=int(frame_end),
        start_positions=start_positions,
        end_positions=end_positions,
        mean_displacement_m=round(mean_disp, 6),
        max_displacement_m=round(max_disp, 6),
        has_nan=has_nan,
        frozen=frozen,
    )


def simulate_soft_body_and_freeze(
    obj: Any,
    *,
    frame_start: int = 1,
    frame_end: int = 25,
    collision_objs: Iterable[Any] = (),
    goal_strength: float = 0.0,
    pull: float = 0.5,
    push: float = 0.5,
    bend: float = 0.5,
    damping: float = 0.5,
    freeze_mesh: bool = True,
    bpy_mod: Any = None,
) -> SoftBodySimResult:
    """Run headless Soft Body simulation via scene.frame_set + depsgraph.update and optionally freeze the mesh."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if obj is None or getattr(obj, "type", None) != "MESH" or obj.data is None:
        raise ValueError("simulate_soft_body_and_freeze requires a MESH object")
    if int(frame_end) <= int(frame_start):
        raise ValueError(f"frame_end ({frame_end}) must be > frame_start ({frame_start})")

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()
    scene = bpy_mod.context.scene
    prev_frame = int(scene.frame_current)
    prev_start = int(scene.frame_start)
    prev_end = int(scene.frame_end)

    added_colliders: list[tuple[Any, Any]] = []
    for col_obj in collision_objs or ():
        if col_obj is None or getattr(col_obj, "type", None) != "MESH":
            continue
        if not any(m.type == "COLLISION" for m in col_obj.modifiers):
            cmod = col_obj.modifiers.new(name="OmniForgeCollision", type="COLLISION")
            added_colliders.append((col_obj, cmod))

    sb_mod = next((m for m in obj.modifiers if m.type == "SOFT_BODY"), None)
    if sb_mod is None:
        sb_mod = obj.modifiers.new(name="OmniForgeSoftBody", type="SOFT_BODY")

    gs = float(goal_strength)
    sb_mod.settings.use_goal = gs > 0.0
    if gs > 0.0:
        sb_mod.settings.goal_default = max(0.0, min(1.0, gs))
    sb_mod.settings.pull = max(0.0, min(0.999, float(pull)))
    sb_mod.settings.push = max(0.0, min(0.999, float(push)))
    sb_mod.settings.bend = max(0.0, min(10.0, float(bend)))
    sb_mod.settings.damping = max(0.0, min(50.0, float(damping)))
    sb_mod.point_cache.frame_start = int(frame_start)
    sb_mod.point_cache.frame_end = int(frame_end)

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
            baked_mesh.name = f"{old_mesh.name}_softbody_baked"
            obj.data = baked_mesh
            obj.modifiers.remove(sb_mod)
            if old_mesh.users == 0:
                bpy_mod.data.meshes.remove(old_mesh)
            frozen = True
    finally:
        if freeze_mesh:
            for col_obj, cmod in added_colliders:
                if cmod is not None and cmod.name in col_obj.modifiers:
                    col_obj.modifiers.remove(cmod)
        scene.frame_start = prev_start
        scene.frame_end = prev_end
        scene.frame_set(prev_frame)

    return SoftBodySimResult(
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
