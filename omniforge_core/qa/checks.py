"""Automated technical and spatial QA checks for all 4 universal sockets."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..kernel.contracts import VALID_FORGE_ROLES
from ..sandbox.worker import compute_sha256


@dataclass(frozen=True)
class QAResult:
    passed: bool
    socket: str
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpatialQAConfig:
    """Optional spatial and material QA checks for assembled scenes/districts."""

    check_overlap: bool = False
    overlap_epsilon: float = 0.02
    check_internal_overlap: bool = False
    check_grounding: bool = False
    ground_z: float = 0.0
    ground_tolerance: float = 0.15
    max_penetration: float = 0.25
    check_materials: bool = False


def _is_finite_vec(vec) -> bool:
    return all(math.isfinite(float(c)) for c in vec)


def _is_finite_matrix(mat) -> bool:
    for row in mat:
        for val in row:
            if not math.isfinite(float(val)):
                return False
    return True


def _expand_aabb_with_mesh(mesh, world_matrix, min_co: list[float], max_co: list[float]) -> bool:
    if len(mesh.vertices) == 0:
        return False
    for v in mesh.vertices:
        wco = world_matrix @ v.co
        if not _is_finite_vec(wco):
            return False
        for i in range(3):
            c = float(wco[i])
            if c < min_co[i]:
                min_co[i] = c
            if c > max_co[i]:
                max_co[i] = c
    return True


def _instance_world_matrix(world_mat, inst_col):
    from mathutils import Matrix, Vector  # type: ignore

    offset = Vector(inst_col.instance_offset)
    if offset.length_squared > 0.0:
        return world_mat @ Matrix.Translation(-offset)
    return world_mat


def _expand_aabb_for_object(
    obj,
    parent_matrix,
    min_co: list[float],
    max_co: list[float],
    depth: int = 0,
) -> bool:
    if depth > 8:
        return False
    if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
        return False

    world_mat = parent_matrix @ obj.matrix_world if parent_matrix is not None else obj.matrix_world

    if obj.type == "MESH" and obj.data is not None:
        return _expand_aabb_with_mesh(obj.data, world_mat, min_co, max_co)

    if obj.type == "EMPTY" and obj.instance_type == "COLLECTION" and obj.instance_collection is not None:
        inst_mat = _instance_world_matrix(world_mat, obj.instance_collection)
        found_any = False
        for child in obj.instance_collection.all_objects:
            if _expand_aabb_for_object(child, inst_mat, min_co, max_co, depth=depth + 1):
                found_any = True
        return found_any

    return False


def compute_object_world_aabb(
    obj,
    *,
    parent_matrix=None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Compute world-space AABB for a MESH or a Collection-Instanced EMPTY."""
    min_co = [math.inf, math.inf, math.inf]
    max_co = [-math.inf, -math.inf, -math.inf]
    if not _expand_aabb_for_object(obj, parent_matrix, min_co, max_co, depth=0):
        return None
    if any(not math.isfinite(c) for c in min_co + max_co):
        return None
    return (
        (round(min_co[0], 5), round(min_co[1], 5), round(min_co[2], 5)),
        (round(max_co[0], 5), round(max_co[1], 5), round(max_co[2], 5)),
    )


def _iter_referenced_meshes(obj, depth: int = 0):
    if depth > 8:
        return
    if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
        return
    if obj.type == "MESH" and obj.data is not None:
        yield obj.name, obj.data
    elif obj.type == "EMPTY" and obj.instance_type == "COLLECTION" and obj.instance_collection is not None:
        for child in obj.instance_collection.all_objects:
            yield from _iter_referenced_meshes(child, depth=depth + 1)


def _iter_referenced_meshes_with_matrix(obj, parent_matrix=None, depth: int = 0):
    if depth > 8:
        return
    if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
        return
    world_mat = parent_matrix @ obj.matrix_world if parent_matrix is not None else obj.matrix_world
    if obj.type == "MESH" and obj.data is not None:
        yield (
            obj.name,
            obj.data,
            world_mat,
            obj.get("forge_role", "render_primary"),
            bool(obj.hide_render),
        )
    elif obj.type == "EMPTY" and obj.instance_type == "COLLECTION" and obj.instance_collection is not None:
        inst_mat = _instance_world_matrix(world_mat, obj.instance_collection)
        for child in obj.instance_collection.all_objects:
            yield from _iter_referenced_meshes_with_matrix(child, inst_mat, depth=depth + 1)


def _iter_support_meshes_with_matrix(
    obj,
    parent_matrix=None,
    *,
    inherited_support: bool = False,
    depth: int = 0,
):
    """Yield (mesh, world_matrix) for all objects tagged forge_ground=True or forge_support=True,
    including those nested inside EMPTY Collection Instances.
    """
    if depth > 8:
        return
    if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
        return
    is_support = inherited_support or bool(obj.get("forge_ground", False)) or bool(obj.get("forge_support", False))
    world_mat = parent_matrix @ obj.matrix_world if parent_matrix is not None else obj.matrix_world
    if obj.type == "MESH" and obj.data is not None:
        if is_support:
            yield obj.data, world_mat
    elif obj.type == "EMPTY" and obj.instance_type == "COLLECTION" and obj.instance_collection is not None:
        inst_mat = _instance_world_matrix(world_mat, obj.instance_collection)
        for child in obj.instance_collection.all_objects:
            yield from _iter_support_meshes_with_matrix(
                child,
                inst_mat,
                inherited_support=is_support,
                depth=depth + 1,
            )


def _build_support_bvh(objects: list[Any]):
    """Build a world-space BVHTree over triangulated forge_ground / forge_support surfaces."""
    from mathutils.bvhtree import BVHTree  # type: ignore

    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []

    for obj in objects:
        for mesh, world_mat in _iter_support_meshes_with_matrix(obj):
            if len(mesh.vertices) == 0 or len(mesh.polygons) == 0:
                continue
            base_idx = len(verts)
            for v in mesh.vertices:
                wco = world_mat @ v.co
                verts.append((float(wco.x), float(wco.y), float(wco.z)))
            for poly in mesh.polygons:
                pverts = poly.vertices
                if len(pverts) < 3:
                    continue
                v0 = base_idx + int(pverts[0])
                for k in range(1, len(pverts) - 1):
                    tris.append((v0, base_idx + int(pverts[k]), base_idx + int(pverts[k + 1])))

    if not verts or not tris:
        return None
    return BVHTree.FromPolygons(verts, tris)


def _raycast_support_z(
    bvh,
    omin: tuple[float, float, float],
    omax: tuple[float, float, float],
    default_ground_z: float,
    max_penetration: float = 0.25,
) -> float:
    """Cast 5 downward rays (center + 4 bottom corners) from above the base against support BVH."""
    if bvh is None:
        return default_ground_z

    from mathutils import Vector  # type: ignore

    min_x, min_y, min_z = omin
    max_x, max_y, max_z = omax
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    z_start = max(max_z - 1e-4, min_z + max(float(max_penetration), 0.25) + 0.25)

    inset_x = min(1e-4, (max_x - min_x) * 0.01)
    inset_y = min(1e-4, (max_y - min_y) * 0.01)
    x0, x1 = min_x + inset_x, max_x - inset_x
    y0, y1 = min_y + inset_y, max_y - inset_y

    origins = (
        Vector((cx, cy, z_start)),
        Vector((x0, y0, z_start)),
        Vector((x1, y0, z_start)),
        Vector((x0, y1, z_start)),
        Vector((x1, y1, z_start)),
    )
    direction = Vector((0.0, 0.0, -1.0))

    hit_zs: list[float] = []
    for origin in origins:
        hit_loc, _normal, _index, _dist = bvh.ray_cast(origin, direction)
        if hit_loc is not None:
            hit_zs.append(float(hit_loc.z))

    return max(hit_zs) if hit_zs else default_ground_z


def _is_internal_overlap_excluded(obj) -> bool:
    """Return True if a child object inside a Collection Instance is exempt from internal overlap."""
    if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
        return True
    if bool(obj.get("forge_ground", False)) or bool(obj.get("forge_support", False)):
        return True
    if bool(obj.get("forge_structural_joint", False)) or bool(obj.get("forge_ignore_overlap", False)):
        return True
    return False


def _check_instance_internal_overlaps(
    inst_obj,
    parent_matrix,
    eps: float,
    errors: list[str],
    defects: list[dict[str, Any]],
    *,
    instance_path: str = "",
    depth: int = 0,
) -> None:
    """Recursively check pairwise 3D AABB overlaps between children inside an EMPTY Collection Instance."""
    if depth > 8:
        return
    if inst_obj.type != "EMPTY" or inst_obj.instance_type != "COLLECTION" or inst_obj.instance_collection is None:
        return

    world_mat = parent_matrix @ inst_obj.matrix_world if parent_matrix is not None else inst_obj.matrix_world
    inst_mat = _instance_world_matrix(world_mat, inst_obj.instance_collection)
    label = f"{instance_path}::{inst_obj.name}" if instance_path else inst_obj.name

    child_aabbs: list[tuple[Any, tuple[tuple[float, float, float], tuple[float, float, float]]]] = []
    nested_instances: list[Any] = []

    for child in list(inst_obj.instance_collection.all_objects):
        if child.type == "EMPTY" and child.instance_type == "COLLECTION" and child.instance_collection is not None:
            if child.get("forge_role", "render_primary") not in ("collision_proxy", "helper"):
                nested_instances.append(child)
        if _is_internal_overlap_excluded(child):
            continue
        if child.type == "MESH" or (
            child.type == "EMPTY" and child.instance_type == "COLLECTION" and child.instance_collection is not None
        ):
            aabb = compute_object_world_aabb(child, parent_matrix=inst_mat)
            if aabb is not None:
                child_aabbs.append((child, aabb))

    for i in range(len(child_aabbs)):
        ca, (amin, amax) = child_aabbs[i]
        for j in range(i + 1, len(child_aabbs)):
            cb, (bmin, bmax) = child_aabbs[j]
            dx = min(amax[0], bmax[0]) - max(amin[0], bmin[0])
            dy = min(amax[1], bmax[1]) - max(amin[1], bmin[1])
            dz = min(amax[2], bmax[2]) - max(amin[2], bmin[2])
            if dx > eps and dy > eps and dz > eps:
                msg = (
                    f"internal_clipping: inside instance {label!r}, objects {ca.name!r} and {cb.name!r} overlap "
                    f"(dx={dx:.3f}m, dy={dy:.3f}m, dz={dz:.3f}m)"
                )
                errors.append(msg)
                defects.append(
                    {
                        "code": "internal_clipping",
                        "instance": label,
                        "objects": [ca.name, cb.name],
                        "overlap_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
                    }
                )

    for nested in nested_instances:
        _check_instance_internal_overlaps(
            nested,
            inst_mat,
            eps,
            errors,
            defects,
            instance_path=label,
            depth=depth + 1,
        )


def _check_mesh_data(
    owner_name: str,
    mesh,
    world_matrix,
    *,
    printable_cad: bool = False,
    role: str = "render_primary",
    hide_render: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    vert_count = len(mesh.vertices)
    poly_count = len(mesh.polygons)

    if vert_count == 0 or poly_count == 0:
        errors.append(f"Mesh object {owner_name!r} has empty geometry (verts={vert_count}, polys={poly_count})")
        return errors, {"verts": vert_count, "polys": poly_count}

    min_co = [math.inf, math.inf, math.inf]
    max_co = [-math.inf, -math.inf, -math.inf]

    for v in mesh.vertices:
        if not _is_finite_vec(v.co):
            errors.append(f"Mesh object {owner_name!r} contains NaN/Inf vertex coordinates")
            break
        wco = world_matrix @ v.co
        if not _is_finite_vec(wco):
            errors.append(f"Mesh object {owner_name!r} has non-finite world transform")
            break
        for i in range(3):
            c = float(wco[i])
            if c < min_co[i]:
                min_co[i] = c
            if c > max_co[i]:
                max_co[i] = c

    dims = [max_co[i] - min_co[i] for i in range(3)] if not errors else [0.0, 0.0, 0.0]
    if not errors and max(dims) <= 1e-7:
        errors.append(f"Mesh object {owner_name!r} has degenerate zero-size bounds")

    if role == "render_primary" and hide_render:
        errors.append(f"Primary mesh object {owner_name!r} is hidden from render (hide_render=True)")

    if printable_cad and not errors:
        import bmesh  # type: ignore

        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
            if non_manifold > 0:
                errors.append(
                    f"printable_cad mesh {owner_name!r} has {non_manifold} non-manifold edge(s)"
                )
        finally:
            bm.free()

    return errors, {
        "verts": vert_count,
        "polys": poly_count,
        "dims": [round(d, 5) for d in dims],
        "bounds_min": [round(c, 5) for c in min_co] if not errors else None,
        "bounds_max": [round(c, 5) for c in max_co] if not errors else None,
    }


def _check_mesh_object(obj, *, printable_cad: bool = False) -> tuple[list[str], dict[str, Any]]:
    return _check_mesh_data(
        obj.name,
        obj.data,
        obj.matrix_world,
        printable_cad=printable_cad,
        role=obj.get("forge_role", "render_primary"),
        hide_render=bool(obj.hide_render),
    )


def check_mesh_or_collection(
    collection,
    *,
    socket: str = "collection",
    printable_cad: bool = False,
    spatial_qa: SpatialQAConfig | None = None,
) -> QAResult:
    """Validate 'mesh' or 'collection' socket outputs, plus optional spatial/material checks."""
    errors: list[str] = []
    warnings_list: list[str] = []
    defects: list[dict[str, Any]] = []

    if collection is None:
        return QAResult(passed=False, socket=socket, errors=("Owned collection is None",))

    objects = list(collection.all_objects)
    if not objects:
        return QAResult(
            passed=False,
            socket=socket,
            errors=(f"Collection {collection.name!r} contains no objects",),
        )

    mesh_objs = [o for o in objects if o.type == "MESH"]
    inst_objs = [
        o for o in objects
        if o.type == "EMPTY" and o.instance_type == "COLLECTION" and o.instance_collection is not None
    ]
    if socket == "mesh" and not mesh_objs:
        errors.append(f"Socket 'mesh' requires at least one MESH object in {collection.name!r}")

    total_verts = 0
    total_polys = 0
    unique_verts = 0
    unique_polys = 0
    unique_mesh_names: set[str] = set()
    checked_geom_meshes: set[str] = set()
    render_primary_count = 0
    world_aabbs: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}

    for obj in objects:
        role = obj.get("forge_role", "render_primary")
        if role not in VALID_FORGE_ROLES:
            errors.append(f"Object {obj.name!r} has invalid forge_role={role!r}")
        elif role == "render_primary":
            render_primary_count += 1

        if obj.type == "MESH" and obj.data is not None:
            mesh = obj.data
            obj_errs, m = _check_mesh_object(obj, printable_cad=printable_cad)
            errors.extend(obj_errs)
            checked_geom_meshes.add(mesh.name)
            total_verts += m["verts"]
            total_polys += m["polys"]
            if mesh.name not in unique_mesh_names:
                unique_mesh_names.add(mesh.name)
                unique_verts += m["verts"]
                unique_polys += m["polys"]
        elif obj in inst_objs:
            if role == "render_primary" and bool(obj.hide_render):
                errors.append(f"Primary instance object {obj.name!r} is hidden from render (hide_render=True)")
            # Validate finiteness of EVERY EMPTY instance transform BEFORE child_mesh.name deduplication
            if not _is_finite_matrix(obj.matrix_world):
                errors.append(f"Instance object {obj.name!r} has non-finite world transform")
            for child_name, child_mesh, child_wmat, child_role, child_hide in _iter_referenced_meshes_with_matrix(obj):
                if not _is_finite_matrix(child_wmat):
                    errors.append(f"Mesh object '{obj.name}::{child_name}' has non-finite world transform")
                v_cnt = len(child_mesh.vertices)
                p_cnt = len(child_mesh.polygons)
                total_verts += v_cnt
                total_polys += p_cnt
                if child_mesh.name not in unique_mesh_names:
                    unique_mesh_names.add(child_mesh.name)
                    unique_verts += v_cnt
                    unique_polys += p_cnt
                if child_mesh.name not in checked_geom_meshes:
                    checked_geom_meshes.add(child_mesh.name)
                    inst_errs, _ = _check_mesh_data(
                        f"{obj.name}::{child_name}",
                        child_mesh,
                        child_wmat,
                        printable_cad=printable_cad,
                        role=child_role,
                        hide_render=child_hide,
                    )
                    errors.extend(inst_errs)

        if role == "render_primary" and (obj.type == "MESH" or obj in inst_objs):
            aabb = compute_object_world_aabb(obj)
            if aabb is not None:
                world_aabbs[obj.name] = aabb

    # Optional spatial & material QA checks
    if spatial_qa is not None:
        non_ground = [
            o for o in objects
            if o.name in world_aabbs
            and not bool(o.get("forge_ground", False))
            and not bool(o.get("forge_support", False))
            and not bool(o.get("forge_ignore_overlap", False))
        ]
        support_objs = [
            o for o in objects
            if o.name in world_aabbs
            and not bool(o.get("forge_ground", False))
            and bool(o.get("forge_support", False))
            and not bool(o.get("forge_ignore_overlap", False))
            and not bool(o.get("forge_structural_joint", False))
        ]

        if spatial_qa.check_overlap:
            eps = float(spatial_qa.overlap_epsilon)
            # Check (regular, regular) and (forge_support, forge_support) pairs while
            # keeping (regular, forge_support) exempt so objects on concave supports do not false-fail.
            for group in (non_ground, support_objs):
                for i in range(len(group)):
                    oa = group[i]
                    amin, amax = world_aabbs[oa.name]
                    for j in range(i + 1, len(group)):
                        ob = group[j]
                        bmin, bmax = world_aabbs[ob.name]
                        dx = min(amax[0], bmax[0]) - max(amin[0], bmin[0])
                        dy = min(amax[1], bmax[1]) - max(amin[1], bmin[1])
                        dz = min(amax[2], bmax[2]) - max(amin[2], bmin[2])
                        if dx > eps and dy > eps and dz > eps:
                            msg = (
                                f"clipping: objects {oa.name!r} and {ob.name!r} overlap "
                                f"(dx={dx:.3f}m, dy={dy:.3f}m, dz={dz:.3f}m)"
                            )
                            errors.append(msg)
                            defects.append(
                                {
                                    "code": "clipping",
                                    "objects": [oa.name, ob.name],
                                    "overlap_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
                                }
                            )

        if spatial_qa.check_internal_overlap:
            eps = float(spatial_qa.overlap_epsilon)
            for inst_obj in inst_objs:
                if inst_obj.get("forge_role", "render_primary") != "render_primary":
                    continue
                _check_instance_internal_overlaps(inst_obj, None, eps, errors, defects)

        if spatial_qa.check_grounding:
            gz = float(spatial_qa.ground_z)
            tol = float(spatial_qa.ground_tolerance)
            pen = float(spatial_qa.max_penetration)
            support_bvh = _build_support_bvh(objects)
            grounding_targets = [
                o for o in objects
                if o.name in world_aabbs
                and not bool(o.get("forge_ground", False))
                and not bool(o.get("forge_support", False))
                and not bool(o.get("forge_wall_mounted", False))
                and not bool(o.get("forge_ceiling_mounted", False))
            ]
            for o in grounding_targets:
                omin, omax = world_aabbs[o.name]
                zmin = omin[2]
                support_z = _raycast_support_z(support_bvh, omin, omax, gz, max_penetration=pen)
                if zmin > support_z + tol:
                    msg = (
                        f"floating: object {o.name!r} min_z={zmin:.3f}m > "
                        f"support_z({support_z:.3f}m)+{tol:.3f}m"
                    )
                    errors.append(msg)
                    defects.append(
                        {
                            "code": "floating",
                            "object": o.name,
                            "min_z": zmin,
                            "support_z": round(support_z, 5),
                        }
                    )
                elif zmin < support_z - pen:
                    msg = (
                        f"sunken: object {o.name!r} min_z={zmin:.3f}m < "
                        f"support_z({support_z:.3f}m)-{pen:.3f}m"
                    )
                    errors.append(msg)
                    defects.append(
                        {
                            "code": "sunken",
                            "object": o.name,
                            "min_z": zmin,
                            "support_z": round(support_z, 5),
                        }
                    )

        if spatial_qa.check_materials:
            checked_meshes = set()
            for o in objects:
                if o.get("forge_role", "render_primary") != "render_primary":
                    continue
                for owner_name, mesh in _iter_referenced_meshes(o):
                    key = (owner_name, mesh.name)
                    if key in checked_meshes:
                        continue
                    checked_meshes.add(key)
                    has_mat = any(m is not None for m in mesh.materials)
                    if not has_mat:
                        msg = f"missing_material: primary mesh {owner_name!r} ({mesh.name!r}) has no assigned material"
                        errors.append(msg)
                        defects.append({"code": "missing_material", "object": owner_name, "mesh": mesh.name})

    if render_primary_count == 0:
        warnings_list.append("Collection has no objects with forge_role='render_primary'")

    return QAResult(
        passed=(len(errors) == 0),
        socket=socket,
        errors=tuple(errors),
        warnings=tuple(warnings_list),
        metrics={
            "object_count": len(objects),
            "mesh_count": len(mesh_objs),
            "instance_count": len(inst_objs),
            "unique_mesh_count": len(unique_mesh_names),
            "total_verts": total_verts,
            "total_polys": total_polys,
            "unique_verts": unique_verts,
            "unique_polys": unique_polys,
            "render_primary_count": render_primary_count,
            "world_aabbs": world_aabbs,
            "defects": defects,
        },
    )


def check_data_table(
    table_path: str | Path,
    *,
    required_keys: tuple[str, ...] = (),
) -> QAResult:
    """Validate 'data_table' socket output (JSON / JSONL / CSV)."""
    p = Path(table_path)
    if not p.is_file():
        return QAResult(passed=False, socket="data_table", errors=(f"File not found: {p}",))
    if p.stat().st_size == 0:
        return QAResult(passed=False, socket="data_table", errors=(f"Empty data_table file: {p}",))

    suffix = p.suffix.lower()
    errors: list[str] = []
    record_count = 0

    try:
        if suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                record_count = len(data)
                if record_count == 0:
                    errors.append("JSON array is empty")
                elif required_keys and isinstance(data[0], dict):
                    missing = [k for k in required_keys if k not in data[0]]
                    if missing:
                        errors.append(f"Missing required keys in JSON record: {missing}")
            elif isinstance(data, dict):
                record_count = len(data)
                if record_count == 0:
                    errors.append("JSON object is empty")
                missing = [k for k in required_keys if k not in data]
                if missing:
                    errors.append(f"Missing required keys in JSON object: {missing}")
            else:
                errors.append(f"Unsupported JSON root type: {type(data).__name__}")

        elif suffix == ".jsonl":
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                errors.append("JSONL file has no records")
            for idx, ln in enumerate(lines):
                rec = json.loads(ln)
                if required_keys and isinstance(rec, dict):
                    missing = [k for k in required_keys if k not in rec]
                    if missing:
                        errors.append(f"JSONL line {idx + 1} missing keys: {missing}")
                        break
            record_count = len(lines)

        elif suffix == ".csv":
            with p.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            record_count = len(rows)
            if record_count == 0:
                errors.append("CSV file has no data rows")
            if required_keys and reader.fieldnames:
                missing = [k for k in required_keys if k not in reader.fieldnames]
                if missing:
                    errors.append(f"CSV missing required columns: {missing}")
        else:
            errors.append(f"Unsupported data_table extension: {suffix!r}")
    except Exception as exc:
        errors.append(f"Failed to parse {p.name}: {type(exc).__name__}: {exc}")

    return QAResult(
        passed=(len(errors) == 0),
        socket="data_table",
        errors=tuple(errors),
        metrics={"record_count": record_count, "size_bytes": p.stat().st_size},
    )


def check_export_bundle(
    export_dir: str | Path,
    manifest_path: str | Path | None = None,
) -> QAResult:
    """Validate 'export_bundle' socket output: file existence, non-zero size, SHA-256."""
    edir = Path(export_dir).resolve()
    mpath = Path(manifest_path).resolve() if manifest_path else (edir / "sha256_manifest.json")

    errors: list[str] = []
    if not edir.is_dir():
        return QAResult(passed=False, socket="export_bundle", errors=(f"Export dir missing: {edir}",))
    if not mpath.is_file():
        return QAResult(passed=False, socket="export_bundle", errors=(f"SHA-256 manifest missing: {mpath}",))

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest:
        return QAResult(passed=False, socket="export_bundle", errors=("SHA-256 manifest is empty",))

    total_bytes = 0
    for rel_path, meta in manifest.items():
        fp = edir / rel_path
        if not fp.is_file():
            errors.append(f"Exported file missing: {rel_path}")
            continue
        size = fp.stat().st_size
        if size <= 0:
            errors.append(f"Exported file is zero-length: {rel_path}")
            continue
        actual_hash = compute_sha256(fp)
        if actual_hash != meta.get("sha256"):
            errors.append(f"SHA-256 mismatch for {rel_path}")
        total_bytes += size

    return QAResult(
        passed=(len(errors) == 0),
        socket="export_bundle",
        errors=tuple(errors),
        metrics={"file_count": len(manifest), "total_bytes": total_bytes},
    )


def check_objects_geometry(
    objects: list[Any],
    *,
    socket: str = "collection",
    printable_cad: bool = False,
    spatial_qa: SpatialQAConfig | None = None,
) -> QAResult:
    """Validate geometry, finite transforms, non-manifold edges, and optional materials for specific objects."""
    errors: list[str] = []
    defects: list[dict[str, Any]] = []
    checked_meshes: set[str] = set()
    total_verts = 0
    total_polys = 0
    mesh_count = 0

    for obj in objects:
        if obj is None:
            continue
        role = obj.get("forge_role", "render_primary")
        if role not in VALID_FORGE_ROLES:
            errors.append(f"Object {obj.name!r} has invalid forge_role={role!r}")

        if obj.type == "MESH" and obj.data is not None:
            mesh_count += 1
            obj_errs, m = _check_mesh_object(obj, printable_cad=printable_cad)
            errors.extend(obj_errs)
            total_verts += m["verts"]
            total_polys += m["polys"]
        elif obj.type == "EMPTY" and obj.instance_type == "COLLECTION" and obj.instance_collection is not None:
            if role == "render_primary" and bool(obj.hide_render):
                errors.append(f"Primary instance object {obj.name!r} is hidden from render (hide_render=True)")
            if not _is_finite_matrix(obj.matrix_world):
                errors.append(f"Instance object {obj.name!r} has non-finite world transform")
            for child_name, child_mesh, child_wmat, child_role, child_hide in _iter_referenced_meshes_with_matrix(obj):
                if not _is_finite_matrix(child_wmat):
                    errors.append(f"Mesh object '{obj.name}::{child_name}' has non-finite world transform")
                if child_mesh.name not in checked_meshes:
                    checked_meshes.add(child_mesh.name)
                    inst_errs, m = _check_mesh_data(
                        f"{obj.name}::{child_name}",
                        child_mesh,
                        child_wmat,
                        printable_cad=printable_cad,
                        role=child_role,
                        hide_render=child_hide,
                    )
                    errors.extend(inst_errs)
                    total_verts += m["verts"]
                    total_polys += m["polys"]

        if spatial_qa is not None and spatial_qa.check_materials and role == "render_primary":
            for owner_name, mesh in _iter_referenced_meshes(obj):
                has_mat = any(m is not None for m in mesh.materials)
                if not has_mat:
                    msg = f"missing_material: primary mesh {owner_name!r} ({mesh.name!r}) has no assigned material"
                    errors.append(msg)
                    defects.append({"code": "missing_material", "object": owner_name, "mesh": mesh.name})

    return QAResult(
        passed=(len(errors) == 0),
        socket=socket,
        errors=tuple(errors),
        metrics={
            "object_count": len(objects),
            "mesh_count": mesh_count,
            "total_verts": total_verts,
            "total_polys": total_polys,
            "defects": defects,
        },
    )


def check_existing_asset_mutation(
    diff_report,
    *,
    target_refs: tuple[str, ...] | list[str] = (),
) -> QAResult:
    """Validate QA profile 'existing_asset_mutation': reject unauthorized edits and no-op mutations."""
    errors: list[str] = []
    if not diff_report.ok:
        errors.extend(diff_report.errors)
        return QAResult(
            passed=False,
            socket="collection",
            errors=tuple(errors),
            metrics={
                "error_code": diff_report.error_code or "UNAUTHORIZED_MUTATION",
                "mutated_targets": list(diff_report.mutated_targets),
                "unchanged_targets": list(diff_report.unchanged_targets),
                "unauthorized_changed": list(diff_report.unauthorized_changed),
                "unauthorized_deleted": list(diff_report.unauthorized_deleted),
                "unauthorized_added": list(diff_report.unauthorized_added),
            },
        )

    if len(diff_report.mutated_targets) == 0:
        targets_list = list(target_refs) if target_refs else list(diff_report.unchanged_targets)
        errors.append(
            f"NO_OP_MUTATION: none of the permitted target_refs {targets_list} were modified"
        )
        return QAResult(
            passed=False,
            socket="collection",
            errors=tuple(errors),
            metrics={
                "error_code": "NO_OP_MUTATION",
                "mutated_targets": [],
                "unchanged_targets": targets_list,
            },
        )

    return QAResult(
        passed=True,
        socket="collection",
        errors=(),
        metrics={
            "error_code": "",
            "mutated_targets": list(diff_report.mutated_targets),
            "unchanged_targets": list(diff_report.unchanged_targets),
        },
    )


def check_rig_animation(
    collection,
    *,
    require_action: bool = True,
    bpy_mod=None,
) -> QAResult:
    """Validate 'armature' socket and 'rig_animation' QA profile on Blender 5.3.1 Layered Actions."""
    from ..compat.compat_53 import iter_action_fcurves

    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if collection is None:
        return QAResult(passed=False, socket="armature", errors=("Owned collection is None",))

    objects = list(collection.all_objects)
    arm_objs = [o for o in objects if o.type == "ARMATURE" and o.data is not None]
    if not arm_objs:
        return QAResult(
            passed=False,
            socket="armature",
            errors=(f"Collection {collection.name!r} contains no ARMATURE object",),
        )

    errors: list[str] = []
    total_bones = 0
    total_fcurves = 0
    skinned_meshes = 0
    frame_ranges: list[tuple[float, float]] = []
    arm_set = set(arm_objs)

    scene = bpy_mod.context.scene
    prev_frame = int(scene.frame_current)

    try:
        for arm_obj in arm_objs:
            bones = list(arm_obj.data.bones)
            if len(bones) < 1:
                errors.append(f"Armature {arm_obj.name!r} has 0 bones")
                continue
            total_bones += len(bones)

            for bone in bones:
                if not math.isfinite(float(bone.length)) or float(bone.length) <= 1e-5:
                    errors.append(
                        f"Armature {arm_obj.name!r} bone {bone.name!r} has degenerate length={bone.length}"
                    )

            # Determine start/end frames to verify pose matrices
            f_start = float(scene.frame_start)
            f_end = float(scene.frame_end)
            anim_data = getattr(arm_obj, "animation_data", None)
            action = getattr(anim_data, "action", None) if anim_data is not None else None

            if action is not None:
                fcurves = list(iter_action_fcurves(action))
                total_fcurves += len(fcurves)
                fr_start, fr_end = float(action.frame_range[0]), float(action.frame_range[1])
                frame_ranges.append((fr_start, fr_end))
                if require_action:
                    if len(fcurves) < 1:
                        errors.append(f"Armature {arm_obj.name!r} action {action.name!r} has 0 F-curves")
                    if not (math.isfinite(fr_start) and math.isfinite(fr_end)) or fr_end <= fr_start:
                        errors.append(
                            f"Armature {arm_obj.name!r} action {action.name!r} has zero/invalid frame range ({fr_start}, {fr_end})"
                        )
                if math.isfinite(fr_start) and math.isfinite(fr_end) and fr_end >= fr_start:
                    f_start, f_end = fr_start, fr_end
            elif require_action:
                errors.append(f"Armature {arm_obj.name!r} has no bound Action (require_action=True)")

            # Check finiteness of all pose bone matrices at start and end frames
            for check_f in (int(round(f_start)), int(round(f_end))):
                scene.frame_set(check_f)
                if getattr(bpy_mod.context, "view_layer", None) is not None:
                    bpy_mod.context.view_layer.update()
                if arm_obj.pose is not None:
                    for pbone in arm_obj.pose.bones:
                        if not _is_finite_matrix(pbone.matrix):
                            errors.append(
                                f"Armature {arm_obj.name!r} pose bone {pbone.name!r} has non-finite matrix at frame {check_f}"
                            )
                            break
    finally:
        scene.frame_set(prev_frame)

    # Verify skinning weights (vertex_groups) on child or ARMATURE-modified meshes
    for obj in objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        is_child_of_arm = obj.parent in arm_set
        has_arm_mod = any(
            m.type == "ARMATURE" and (m.object is None or m.object in arm_set)
            for m in obj.modifiers
        )
        if is_child_of_arm or has_arm_mod:
            skinned_meshes += 1
            if len(obj.vertex_groups) < 1:
                errors.append(
                    f"Rigged mesh {obj.name!r} has no vertex_groups (missing skinning weights)"
                )

    return QAResult(
        passed=(len(errors) == 0),
        socket="armature",
        errors=tuple(errors),
        metrics={
            "armature_count": len(arm_objs),
            "total_bones": total_bones,
            "total_fcurves": total_fcurves,
            "skinned_meshes": skinned_meshes,
            "frame_ranges": frame_ranges,
        },
    )


def check_simulation_bake(
    verts_start,
    verts_end,
    *,
    min_displacement: float = 1e-3,
) -> QAResult:
    """Validate 'simulation_bake' QA profile: non-zero vertex displacement, 0 NaN/Inf, non-degenerate bounds."""
    v_start = list(verts_start)
    v_end = list(verts_end)
    errors: list[str] = []

    if len(v_start) == 0 or len(v_end) == 0:
        return QAResult(
            passed=False,
            socket="mesh",
            errors=("Simulation vertex arrays are empty",),
            metrics={"vertex_count": 0, "has_nan": False},
        )
    if len(v_start) != len(v_end):
        return QAResult(
            passed=False,
            socket="mesh",
            errors=(f"Vertex count mismatch between start ({len(v_start)}) and end ({len(v_end)})",),
            metrics={"vertex_count": len(v_end), "has_nan": False},
        )

    has_nan = False
    dists: list[float] = []
    min_co = [math.inf, math.inf, math.inf]
    max_co = [-math.inf, -math.inf, -math.inf]

    for va, vb in zip(v_start, v_end):
        if not (_is_finite_vec(va) and _is_finite_vec(vb)):
            has_nan = True
            continue
        dists.append(math.dist((float(va[0]), float(va[1]), float(va[2])), (float(vb[0]), float(vb[1]), float(vb[2]))))
        for i in range(3):
            c = float(vb[i])
            if c < min_co[i]:
                min_co[i] = c
            if c > max_co[i]:
                max_co[i] = c

    if has_nan:
        errors.append("Simulation bake produced NaN/Inf vertex coordinates")

    mean_disp = (sum(dists) / len(dists)) if dists else 0.0
    max_disp = max(dists) if dists else 0.0

    if not has_nan and max_disp < float(min_displacement):
        errors.append(
            f"Simulation bake has negligible deformation (max_displacement={max_disp:.6f}m < {min_displacement}m)"
        )

    dims = [max_co[i] - min_co[i] for i in range(3)] if dists else [0.0, 0.0, 0.0]
    if not has_nan and max(dims) <= 1e-5:
        errors.append(f"Simulation bake has degenerate zero-size bounds (dims={dims})")

    return QAResult(
        passed=(len(errors) == 0),
        socket="mesh",
        errors=tuple(errors),
        metrics={
            "vertex_count": len(v_end),
            "mean_displacement_m": round(mean_disp, 6),
            "max_displacement_m": round(max_disp, 6),
            "has_nan": has_nan,
            "dims": [round(d, 5) for d in dims],
        },
    )
