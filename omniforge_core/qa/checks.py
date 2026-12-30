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
    check_grounding: bool = False
    ground_z: float = 0.0
    ground_tolerance: float = 0.15
    max_penetration: float = 0.25
    check_materials: bool = False


def _is_finite_vec(vec) -> bool:
    return all(math.isfinite(float(c)) for c in vec)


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
        found_any = False
        for child in obj.instance_collection.all_objects:
            if _expand_aabb_for_object(child, world_mat, min_co, max_co, depth=depth + 1):
                found_any = True
        return found_any

    return False


def compute_object_world_aabb(obj) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Compute world-space AABB for a MESH or a Collection-Instanced EMPTY."""
    min_co = [math.inf, math.inf, math.inf]
    max_co = [-math.inf, -math.inf, -math.inf]
    if not _expand_aabb_for_object(obj, None, min_co, max_co, depth=0):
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


def _check_mesh_object(obj, *, printable_cad: bool = False) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    mesh = obj.data
    vert_count = len(mesh.vertices)
    poly_count = len(mesh.polygons)

    if vert_count == 0 or poly_count == 0:
        errors.append(f"Mesh object {obj.name!r} has empty geometry (verts={vert_count}, polys={poly_count})")
        return errors, {"verts": vert_count, "polys": poly_count}

    min_co = [math.inf, math.inf, math.inf]
    max_co = [-math.inf, -math.inf, -math.inf]
    mw = obj.matrix_world

    for v in mesh.vertices:
        if not _is_finite_vec(v.co):
            errors.append(f"Mesh object {obj.name!r} contains NaN/Inf vertex coordinates")
            break
        wco = mw @ v.co
        if not _is_finite_vec(wco):
            errors.append(f"Mesh object {obj.name!r} has non-finite world transform")
            break
        for i in range(3):
            c = float(wco[i])
            if c < min_co[i]:
                min_co[i] = c
            if c > max_co[i]:
                max_co[i] = c

    dims = [max_co[i] - min_co[i] for i in range(3)] if not errors else [0.0, 0.0, 0.0]
    if not errors and max(dims) <= 1e-7:
        errors.append(f"Mesh object {obj.name!r} has degenerate zero-size bounds")

    role = obj.get("forge_role", "render_primary")
    if role == "render_primary" and bool(obj.hide_render):
        errors.append(f"Primary mesh object {obj.name!r} is hidden from render (hide_render=True)")

    if printable_cad and not errors:
        import bmesh  # type: ignore

        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
            if non_manifold > 0:
                errors.append(
                    f"printable_cad mesh {obj.name!r} has {non_manifold} non-manifold edge(s)"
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
    render_primary_count = 0
    world_aabbs: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}

    for obj in objects:
        role = obj.get("forge_role", "render_primary")
        if role not in VALID_FORGE_ROLES:
            errors.append(f"Object {obj.name!r} has invalid forge_role={role!r}")
        elif role == "render_primary":
            render_primary_count += 1

        if obj.type == "MESH":
            obj_errs, m = _check_mesh_object(obj, printable_cad=printable_cad)
            errors.extend(obj_errs)
            total_verts += m["verts"]
            total_polys += m["polys"]

        if role == "render_primary" and (obj.type == "MESH" or obj in inst_objs):
            aabb = compute_object_world_aabb(obj)
            if aabb is not None:
                world_aabbs[obj.name] = aabb

    # Optional spatial & material QA checks
    if spatial_qa is not None:
        non_ground = [
            o for o in objects
            if o.name in world_aabbs and not bool(o.get("forge_ground", False))
        ]

        if spatial_qa.check_overlap:
            eps = float(spatial_qa.overlap_epsilon)
            for i in range(len(non_ground)):
                oa = non_ground[i]
                amin, amax = world_aabbs[oa.name]
                for j in range(i + 1, len(non_ground)):
                    ob = non_ground[j]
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

        if spatial_qa.check_grounding:
            gz = float(spatial_qa.ground_z)
            tol = float(spatial_qa.ground_tolerance)
            pen = float(spatial_qa.max_penetration)
            for o in non_ground:
                omin, _ = world_aabbs[o.name]
                zmin = omin[2]
                if zmin > gz + tol:
                    msg = f"floating: object {o.name!r} min_z={zmin:.3f}m > ground_z+{tol:.3f}m"
                    errors.append(msg)
                    defects.append({"code": "floating", "object": o.name, "min_z": zmin})
                elif zmin < gz - pen:
                    msg = f"sunken: object {o.name!r} min_z={zmin:.3f}m < ground_z-{pen:.3f}m"
                    errors.append(msg)
                    defects.append({"code": "sunken", "object": o.name, "min_z": zmin})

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
            "total_verts": total_verts,
            "total_polys": total_polys,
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
