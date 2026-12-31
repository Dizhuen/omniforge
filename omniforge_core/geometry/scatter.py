"""Universal field-driven surface scatter engine using Blender 5.3.1 Geometry Nodes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .sdf_engine import _fbm_noise_3d


@dataclass(frozen=True)
class SurfaceFieldFilter:
    """Composable scalar-field filter for surface point placement (JSON-serializable)."""

    normal_dir: tuple[float, float, float] = (0.0, 0.0, 1.0)
    min_normal_dot: float = -1.0
    max_normal_dot: float = 1.0
    z_min: float | None = None
    z_max: float | None = None
    curvature_min: float | None = None
    curvature_max: float | None = None
    ao_max: float | None = None
    ao_min: float | None = None
    ao_radius: float | None = None
    proximity_objs: tuple[str, ...] = ()
    proximity_min: float | None = None
    proximity_max: float | None = None
    noise_scale: float = 0.0
    noise_threshold: float = 0.0
    noise_seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "normal_dir": list(self.normal_dir),
            "min_normal_dot": float(self.min_normal_dot),
            "max_normal_dot": float(self.max_normal_dot),
            "z_min": self.z_min,
            "z_max": self.z_max,
            "curvature_min": self.curvature_min,
            "curvature_max": self.curvature_max,
            "ao_max": self.ao_max,
            "ao_min": self.ao_min,
            "ao_radius": self.ao_radius,
            "proximity_objs": list(self.proximity_objs),
            "proximity_min": self.proximity_min,
            "proximity_max": self.proximity_max,
            "noise_scale": float(self.noise_scale),
            "noise_threshold": float(self.noise_threshold),
            "noise_seed": int(self.noise_seed),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SurfaceFieldFilter":
        if not data:
            return cls()
        nd = data.get("normal_dir", (0.0, 0.0, 1.0))
        if not isinstance(nd, (list, tuple)) or len(nd) != 3:
            raise ValueError(f"normal_dir must be a 3-element sequence, got {nd!r}")
        prox = data.get("proximity_objs", ())
        return cls(
            normal_dir=(float(nd[0]), float(nd[1]), float(nd[2])),
            min_normal_dot=float(data.get("min_normal_dot", -1.0)),
            max_normal_dot=float(data.get("max_normal_dot", 1.0)),
            z_min=None if data.get("z_min") is None else float(data["z_min"]),
            z_max=None if data.get("z_max") is None else float(data["z_max"]),
            curvature_min=None if data.get("curvature_min") is None else float(data["curvature_min"]),
            curvature_max=None if data.get("curvature_max") is None else float(data["curvature_max"]),
            ao_max=None if data.get("ao_max") is None else float(data["ao_max"]),
            ao_min=None if data.get("ao_min") is None else float(data["ao_min"]),
            ao_radius=None if data.get("ao_radius") is None else float(data["ao_radius"]),
            proximity_objs=tuple(str(x) for x in prox),
            proximity_min=None if data.get("proximity_min") is None else float(data["proximity_min"]),
            proximity_max=None if data.get("proximity_max") is None else float(data["proximity_max"]),
            noise_scale=float(data.get("noise_scale", 0.0)),
            noise_threshold=float(data.get("noise_threshold", 0.0)),
            noise_seed=int(data.get("noise_seed", 0)),
        )


def _extract_surface_triangles(
    surface_objs: list[Any],
    *,
    need_curvature: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Extract world-space triangles via mesh.calc_loop_triangles() along with optional vertex curvature."""
    from mathutils import Vector  # type: ignore

    v0_list: list[list[float]] = []
    v1_list: list[list[float]] = []
    v2_list: list[list[float]] = []
    n_list: list[list[float]] = []
    area_list: list[float] = []
    curv_list: list[float] = []

    bvh_verts: list[tuple[float, float, float]] = []
    bvh_tris: list[tuple[int, int, int]] = []
    vert_offset = 0

    for obj in surface_objs:
        mesh = obj.data
        mesh.calc_loop_triangles()
        mw = obj.matrix_world
        nmat = mw.to_3x3().inverted_safe().transposed()

        n_verts = len(mesh.vertices)
        world_verts = [mw @ v.co for v in mesh.vertices]
        for wv in world_verts:
            bvh_verts.append((float(wv.x), float(wv.y), float(wv.z)))

        vert_curv: np.ndarray | None = None
        if need_curvature and n_verts > 0:
            # Compute local mean angular deviation of adjacent polygon normals around each vertex
            adj_normals: list[list[Vector]] = [[] for _ in range(n_verts)]
            for poly in mesh.polygons:
                wn = (nmat @ poly.normal).normalized()
                for vi in poly.vertices:
                    adj_normals[vi].append(wn)
            vert_curv = np.zeros(n_verts, dtype=np.float32)
            for vi, nlist in enumerate(adj_normals):
                if len(nlist) <= 1:
                    continue
                avg = Vector((0.0, 0.0, 0.0))
                for vn in nlist:
                    avg += vn
                if avg.length > 1e-8:
                    avg.normalize()
                    ang_sum = sum(math.acos(max(-1.0, min(1.0, float(vn.dot(avg))))) for vn in nlist)
                    vert_curv[vi] = float(ang_sum / len(nlist))

        for tri in mesh.loop_triangles:
            i0, i1, i2 = int(tri.vertices[0]), int(tri.vertices[1]), int(tri.vertices[2])
            p0, p1, p2 = world_verts[i0], world_verts[i1], world_verts[i2]
            cross = (p1 - p0).cross(p2 - p0)
            area = 0.5 * float(cross.length)
            if area <= 1e-12:
                continue
            wn = cross.normalized()
            v0_list.append([float(p0.x), float(p0.y), float(p0.z)])
            v1_list.append([float(p1.x), float(p1.y), float(p1.z)])
            v2_list.append([float(p2.x), float(p2.y), float(p2.z)])
            n_list.append([float(wn.x), float(wn.y), float(wn.z)])
            area_list.append(area)
            if vert_curv is not None:
                curv_list.append(float((vert_curv[i0] + vert_curv[i1] + vert_curv[i2]) / 3.0))
            else:
                curv_list.append(0.0)
            bvh_tris.append((vert_offset + i0, vert_offset + i1, vert_offset + i2))

        vert_offset += n_verts

    if not area_list:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        empty1 = np.zeros(0, dtype=np.float32)
        return empty3, empty3, empty3, empty3, empty1, empty1, bvh_verts, bvh_tris

    return (
        np.asarray(v0_list, dtype=np.float32),
        np.asarray(v1_list, dtype=np.float32),
        np.asarray(v2_list, dtype=np.float32),
        np.asarray(n_list, dtype=np.float32),
        np.asarray(area_list, dtype=np.float64),
        np.asarray(curv_list, dtype=np.float32),
        bvh_verts,
        bvh_tris,
    )


def _hemisphere_rays_local(num_rays: int = 16) -> np.ndarray:
    """Deterministic Fibonacci hemisphere directions around +Z."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs = np.zeros((num_rays, 3), dtype=np.float32)
    for i in range(num_rays):
        z = (i + 0.5) / float(num_rays)  # in (0, 1)
        # Keep rays away from grazing angle (z >= 0.15) to avoid self-intersection
        z = 0.15 + 0.85 * z
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        dirs[i] = (r * math.cos(theta), r * math.sin(theta), z)
    return dirs


def _compute_ao_values(
    pts: np.ndarray,
    normals: np.ndarray,
    bvh: Any,
    ao_radius: float,
    num_rays: int = 16,
) -> np.ndarray:
    """Compute local ambient occlusion (0.0 = occluded crevice, 1.0 = open) via hemisphere BVH ray casts."""
    from mathutils import Vector  # type: ignore

    local_dirs = _hemisphere_rays_local(num_rays)
    n_pts = pts.shape[0]
    ao = np.empty(n_pts, dtype=np.float32)
    inv_rays = 1.0 / float(num_rays)
    eps = min(1e-3, max(1e-5, 0.01 * float(ao_radius)))

    for i in range(n_pts):
        nx, ny, nz = float(normals[i, 0]), float(normals[i, 1]), float(normals[i, 2])
        nvec = Vector((nx, ny, nz))
        if nvec.length < 1e-8:
            ao[i] = 1.0
            continue
        nvec.normalize()
        ref = Vector((1.0, 0.0, 0.0)) if abs(nvec.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        t1 = nvec.cross(ref).normalized()
        t2 = nvec.cross(t1).normalized()
        origin = Vector((float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2]))) + nvec * eps

        hits = 0
        for r_i in range(num_rays):
            lx, ly, lz = float(local_dirs[r_i, 0]), float(local_dirs[r_i, 1]), float(local_dirs[r_i, 2])
            rdir = t1 * lx + t2 * ly + nvec * lz
            loc, _hn, _hi, _hd = bvh.ray_cast(origin, rdir, ao_radius)
            if loc is not None:
                hits += 1
        ao[i] = np.float32(1.0 - hits * inv_rays)
    return ao


def _build_proximity_bvh(proximity_objs: Iterable[Any], bpy_mod: Any) -> Any | None:
    import bmesh  # type: ignore
    from mathutils.bvhtree import BVHTree  # type: ignore

    resolved: list[Any] = []
    for item in proximity_objs:
        if isinstance(item, str):
            obj = bpy_mod.data.objects.get(item)
        else:
            obj = item
        if obj is not None and getattr(obj, "type", None) == "MESH" and obj.data is not None:
            resolved.append(obj)
    if not resolved:
        return None

    verts_all: list[tuple[float, float, float]] = []
    polys_all: list[tuple[int, int, int]] = []
    offset = 0
    for obj in resolved:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.transform(obj.matrix_world)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.verts.ensure_lookup_table()
            for v in bm.verts:
                verts_all.append((float(v.co.x), float(v.co.y), float(v.co.z)))
            for f in bm.faces:
                if len(f.verts) == 3:
                    polys_all.append((offset + f.verts[0].index, offset + f.verts[1].index, offset + f.verts[2].index))
            offset += len(bm.verts)
        finally:
            bm.free()

    if not verts_all or not polys_all:
        return None
    return BVHTree.FromPolygons(verts_all, polys_all, all_triangles=True)


def _compute_euler_rotations(
    normals: np.ndarray,
    *,
    align_to_normal: float,
    random_yaw: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute Euler XYZ rotations aligning +Z to blended surface normal with optional random yaw."""
    from mathutils import Quaternion, Vector  # type: ignore

    n = normals.shape[0]
    eulers = np.zeros((n, 3), dtype=np.float32)
    z_up = Vector((0.0, 0.0, 1.0))
    align = max(0.0, min(1.0, float(align_to_normal)))
    yaws = rng.uniform(0.0, 2.0 * math.pi, size=n) if random_yaw else np.zeros(n, dtype=np.float64)

    for i in range(n):
        nv = Vector((float(normals[i, 0]), float(normals[i, 1]), float(normals[i, 2])))
        if nv.length < 1e-8:
            nv = z_up.copy()
        else:
            nv.normalize()

        if align <= 0.0:
            q_align = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            q_full = z_up.rotation_difference(nv)
            q_align = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(q_full, align)

        if random_yaw:
            q_yaw = Quaternion(z_up, float(yaws[i]))
            q_final = q_align @ q_yaw
        else:
            q_final = q_align

        eu = q_final.to_euler("XYZ")
        eulers[i] = (float(eu.x), float(eu.y), float(eu.z))
    return eulers


def _build_scatter_geometry_nodes(
    host_obj: Any,
    instance_collection: Any,
    *,
    realize_instances: bool,
    bpy_mod: Any,
) -> Any:
    """Attach a lightweight Blender 5.3.1 Geometry Nodes instancer modifier onto host_obj."""
    ng = bpy_mod.data.node_groups.new(f"{host_obj.name}_GN", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = ng.nodes
    links = ng.links

    n_in = nodes.new("NodeGroupInput")
    n_out = nodes.new("NodeGroupOutput")
    n_col = nodes.new("GeometryNodeCollectionInfo")
    n_col.transform_space = "RELATIVE"
    n_col.inputs["Collection"].default_value = instance_collection
    n_col.inputs["Separate Children"].default_value = True
    n_col.inputs["Reset Children"].default_value = True

    n_rot = nodes.new("GeometryNodeInputNamedAttribute")
    n_rot.data_type = "FLOAT_VECTOR"
    n_rot.inputs["Name"].default_value = "scatter_rotation"

    n_scl = nodes.new("GeometryNodeInputNamedAttribute")
    n_scl.data_type = "FLOAT_VECTOR"
    n_scl.inputs["Name"].default_value = "scatter_scale"

    n_idx = nodes.new("GeometryNodeInputNamedAttribute")
    n_idx.data_type = "INT"
    n_idx.inputs["Name"].default_value = "scatter_instance_index"

    n_inst = nodes.new("GeometryNodeInstanceOnPoints")
    n_inst.inputs["Pick Instance"].default_value = True

    links.new(n_in.outputs["Geometry"], n_inst.inputs["Points"])
    links.new(n_col.outputs["Instances"], n_inst.inputs["Instance"])
    links.new(n_idx.outputs["Attribute"], n_inst.inputs["Instance Index"])
    links.new(n_rot.outputs["Attribute"], n_inst.inputs["Rotation"])
    links.new(n_scl.outputs["Attribute"], n_inst.inputs["Scale"])

    if realize_instances:
        n_real = nodes.new("GeometryNodeRealizeInstances")
        links.new(n_inst.outputs["Instances"], n_real.inputs["Geometry"])
        links.new(n_real.outputs["Geometry"], n_out.inputs["Geometry"])
    else:
        links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])

    mod = host_obj.modifiers.new(name="OmniForgeFieldScatter", type="NODES")
    mod.node_group = ng
    return mod


def scatter_instances_on_surface(
    surface_objs: Iterable[Any],
    instance_collection: Any,
    *,
    count: int = 100,
    field_filter: SurfaceFieldFilter | dict[str, Any] | None = None,
    min_spacing: float = 0.0,
    scale_range: tuple[float, float] = (0.8, 1.2),
    align_to_normal: float = 1.0,
    random_yaw: bool = True,
    normal_offset: float = 0.0,
    seed: int = 0,
    realize_instances: bool = False,
    max_instances: int = 5000,
    name: str = "FieldScatter",
    target_collection: Any = None,
    bpy_mod: Any = None,
) -> dict[str, Any]:
    """Scatter arbitrary collection instances over arbitrary MESH surfaces driven by composable scalar fields."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore
    from mathutils import Vector  # type: ignore
    from mathutils.bvhtree import BVHTree  # type: ignore

    req_count = int(count)
    max_inst = int(max_instances)
    if max_inst < 1:
        raise ValueError(f"max_instances must be >= 1, got {max_instances!r}")
    if req_count < 0:
        raise ValueError(f"count must be >= 0, got {count!r}")
    if req_count > max_inst:
        raise ValueError(f"Requested count={req_count} exceeds fail-closed max_instances={max_inst}")

    mesh_objs = [o for o in surface_objs if o is not None and getattr(o, "type", None) == "MESH" and o.data is not None]
    if not mesh_objs:
        raise ValueError("scatter_instances_on_surface requires at least one MESH object in surface_objs")

    if isinstance(instance_collection, str):
        inst_col = bpy_mod.data.collections.get(instance_collection)
    else:
        inst_col = instance_collection
    if inst_col is None or len(inst_col.objects) == 0:
        raise ValueError("instance_collection must be a non-empty Blender Collection")

    if isinstance(field_filter, dict):
        flt = SurfaceFieldFilter.from_dict(field_filter)
    elif field_filter is None:
        flt = SurfaceFieldFilter()
    else:
        flt = field_filter

    s_min, s_max = float(scale_range[0]), float(scale_range[1])
    if s_min <= 0.0 or s_max < s_min:
        raise ValueError(f"Invalid scale_range={scale_range!r}")
    spacing = max(0.0, float(min_spacing))

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    need_curv = flt.curvature_min is not None or flt.curvature_max is not None
    need_ao = flt.ao_min is not None or flt.ao_max is not None
    need_prox = bool(flt.proximity_objs) and (flt.proximity_min is not None or flt.proximity_max is not None)
    need_noise = float(flt.noise_scale) > 0.0

    v0, v1, v2, tri_n, areas, tri_curv, bvh_verts, bvh_tris = _extract_surface_triangles(
        mesh_objs, need_curvature=need_curv
    )
    if areas.size == 0:
        raise ValueError("Surface meshes contain no valid triangles")

    surf_bvh = BVHTree.FromPolygons(bvh_verts, bvh_tris, all_triangles=True) if need_ao else None
    prox_bvh = _build_proximity_bvh(flt.proximity_objs, bpy_mod) if need_prox else None

    # Estimate AO ray radius from surface AABB diagonal (or use explicit override)
    if flt.ao_radius is not None:
        ao_radius = float(flt.ao_radius)
        if ao_radius <= 0.0:
            raise ValueError(f"ao_radius must be > 0, got {flt.ao_radius!r}")
    else:
        all_v_arr = np.asarray(bvh_verts, dtype=np.float32)
        diag = float(np.linalg.norm(all_v_arr.max(axis=0) - all_v_arr.min(axis=0)))
        ao_radius = max(0.02, min(5.0, 0.45 * diag))

    ndir = np.asarray(flt.normal_dir, dtype=np.float32)
    nd_len = float(np.linalg.norm(ndir))
    if nd_len < 1e-8:
        ndir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        ndir = ndir / np.float32(nd_len)

    probs = areas / areas.sum()
    rng = np.random.default_rng(int(seed))

    # Oversample candidates to satisfy selective filters & Poisson spacing
    cand_count = min(max(req_count * 16, 2048), max(max_inst * 12, 24000))
    tri_idx = rng.choice(areas.size, size=cand_count, replace=True, p=probs)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=(cand_count, 1))).astype(np.float32)
    r2 = rng.uniform(0.0, 1.0, size=(cand_count, 1)).astype(np.float32)

    cand_pts = (1.0 - r1) * v0[tri_idx] + (r1 * (1.0 - r2)) * v1[tri_idx] + (r1 * r2) * v2[tri_idx]
    cand_n = tri_n[tri_idx]

    mask = np.ones(cand_count, dtype=bool)
    weights = np.ones(cand_count, dtype=np.float64)

    # 1) Normal orientation filter
    dots = cand_n @ ndir
    mask &= (dots >= np.float32(flt.min_normal_dot)) & (dots <= np.float32(flt.max_normal_dot))

    # 2) Height Z filter
    if flt.z_min is not None:
        mask &= cand_pts[:, 2] >= np.float32(flt.z_min)
    if flt.z_max is not None:
        mask &= cand_pts[:, 2] <= np.float32(flt.z_max)

    # 3) Curvature filter
    if need_curv:
        cand_curv = tri_curv[tri_idx]
        if flt.curvature_min is not None:
            mask &= cand_curv >= np.float32(flt.curvature_min)
        if flt.curvature_max is not None:
            mask &= cand_curv <= np.float32(flt.curvature_max)

    # 4) 3D fBm noise filter (vectorized)
    if need_noise:
        surv = np.nonzero(mask)[0]
        if surv.size > 0:
            raw_n = _fbm_noise_3d(cand_pts[surv], float(flt.noise_scale), 3, int(flt.noise_seed))
            norm_n = 0.5 * (raw_n + np.float32(1.0))
            keep_n = norm_n >= np.float32(flt.noise_threshold)
            mask[surv[~keep_n]] = False
            weights[surv[keep_n]] *= np.maximum(0.05, norm_n[keep_n].astype(np.float64))

    # 5) Proximity filter (BVH on surviving candidates)
    if need_prox and prox_bvh is not None:
        surv = np.nonzero(mask)[0]
        if surv.size > 0:
            dists = np.empty(surv.size, dtype=np.float32)
            for j, ci in enumerate(surv.tolist()):
                _loc, _nm, _fi, d = prox_bvh.find_nearest(
                    Vector((float(cand_pts[ci, 0]), float(cand_pts[ci, 1]), float(cand_pts[ci, 2])))
                )
                dists[j] = np.float32(1e6 if d is None else d)
            keep_p = np.ones(surv.size, dtype=bool)
            if flt.proximity_min is not None:
                keep_p &= dists >= np.float32(flt.proximity_min)
            if flt.proximity_max is not None:
                keep_p &= dists <= np.float32(flt.proximity_max)
            mask[surv[~keep_p]] = False
            if flt.proximity_max is not None and flt.proximity_max > 1e-6:
                w_p = np.clip(1.0 - dists[keep_p] / float(flt.proximity_max), 0.05, 1.0)
                weights[surv[keep_p]] *= w_p

    # 6) Ambient Occlusion filter (BVH hemisphere rays on surviving candidates)
    if need_ao and surf_bvh is not None:
        surv = np.nonzero(mask)[0]
        if surv.size > 0:
            ao_vals = _compute_ao_values(cand_pts[surv], cand_n[surv], surf_bvh, ao_radius=ao_radius, num_rays=16)
            keep_a = np.ones(surv.size, dtype=bool)
            if flt.ao_min is not None:
                keep_a &= ao_vals >= np.float32(flt.ao_min)
            if flt.ao_max is not None:
                keep_a &= ao_vals <= np.float32(flt.ao_max)
            mask[surv[~keep_a]] = False
            if flt.ao_max is not None:
                weights[surv[keep_a]] *= np.clip(1.0 - ao_vals[keep_a].astype(np.float64), 0.05, 1.0)

    valid_idx = np.nonzero(mask)[0]
    rejected_by_field = int(cand_count - valid_idx.size)

    # Order valid candidates probabilistically proportional to field weight (without replacement)
    if valid_idx.size > 0:
        w = weights[valid_idx]
        w_sum = float(w.sum())
        if w_sum > 0.0:
            # Gumbel-max / exponential key trick for weighted permutation without replacement
            u = np.clip(rng.uniform(1e-12, 1.0, size=valid_idx.size), 1e-12, 1.0)
            keys = np.log(u) / np.maximum(w, 1e-12)
            order = valid_idx[np.argsort(-keys)]
        else:
            order = valid_idx.copy()
            rng.shuffle(order)
    else:
        order = np.zeros(0, dtype=np.int64)

    # Poisson-like spatial hash spacing filter
    placed_indices: list[int] = []
    rejected_by_spacing = 0
    if req_count > 0 and order.size > 0:
        if spacing <= 0.0:
            placed_indices = order[:req_count].tolist()
        else:
            inv_cell = 1.0 / spacing
            min_d2 = spacing * spacing
            grid: dict[tuple[int, int, int], list[np.ndarray]] = {}
            for ci in order.tolist():
                if len(placed_indices) >= req_count:
                    break
                pt = cand_pts[ci]
                gx = int(math.floor(float(pt[0]) * inv_cell))
                gy = int(math.floor(float(pt[1]) * inv_cell))
                gz = int(math.floor(float(pt[2]) * inv_cell))
                too_close = False
                for dx in (-1, 0, 1):
                    if too_close:
                        break
                    for dy in (-1, 0, 1):
                        if too_close:
                            break
                        for dz in (-1, 0, 1):
                            bucket = grid.get((gx + dx, gy + dy, gz + dz))
                            if not bucket:
                                continue
                            for other in bucket:
                                diff = pt - other
                                if float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]) < min_d2:
                                    too_close = True
                                    break
                if too_close:
                    rejected_by_spacing += 1
                    continue
                grid.setdefault((gx, gy, gz), []).append(pt)
                placed_indices.append(ci)

    placed_count = len(placed_indices)
    if placed_count > 0:
        p_idx = np.asarray(placed_indices, dtype=np.int64)
        placed_pts = cand_pts[p_idx].copy()
        placed_n = cand_n[p_idx]
        if abs(float(normal_offset)) > 0.0:
            placed_pts = placed_pts + placed_n * np.float32(normal_offset)
        placed_eulers = _compute_euler_rotations(
            placed_n,
            align_to_normal=align_to_normal,
            random_yaw=bool(random_yaw),
            rng=rng,
        )
        scales_1d = rng.uniform(s_min, s_max, size=placed_count).astype(np.float32)
        placed_scales = np.repeat(scales_1d[:, None], 3, axis=1)
        inst_indices = rng.integers(0, len(inst_col.objects), size=placed_count, dtype=np.int32)
        out_min = [float(x) for x in placed_pts.min(axis=0)]
        out_max = [float(x) for x in placed_pts.max(axis=0)]
    else:
        placed_pts = np.zeros((0, 3), dtype=np.float32)
        placed_eulers = np.zeros((0, 3), dtype=np.float32)
        placed_scales = np.zeros((0, 3), dtype=np.float32)
        inst_indices = np.zeros(0, dtype=np.int32)
        out_min = [0.0, 0.0, 0.0]
        out_max = [0.0, 0.0, 0.0]

    # Build point-host mesh with per-point GN attributes
    host_mesh = bpy_mod.data.meshes.new(f"{name}_Points")
    host_mesh.from_pydata(placed_pts.tolist(), [], [])
    host_mesh.update()

    if placed_count > 0:
        rot_attr = host_mesh.attributes.new(name="scatter_rotation", type="FLOAT_VECTOR", domain="POINT")
        rot_attr.data.foreach_set("vector", placed_eulers.ravel().tolist())

        scl_attr = host_mesh.attributes.new(name="scatter_scale", type="FLOAT_VECTOR", domain="POINT")
        scl_attr.data.foreach_set("vector", placed_scales.ravel().tolist())

        idx_attr = host_mesh.attributes.new(name="scatter_instance_index", type="INT", domain="POINT")
        idx_attr.data.foreach_set("value", inst_indices.tolist())

    host_obj = bpy_mod.data.objects.new(name, host_mesh)
    host_obj["forge_role"] = "render_primary"
    tcol = target_collection if target_collection is not None else bpy_mod.context.scene.collection
    tcol.objects.link(host_obj)

    _build_scatter_geometry_nodes(
        host_obj,
        inst_col,
        realize_instances=bool(realize_instances),
        bpy_mod=bpy_mod,
    )

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    depsgraph = bpy_mod.context.evaluated_depsgraph_get()
    eval_host = host_obj.evaluated_get(depsgraph)

    eval_verts = 0
    eval_polys = 0
    if realize_instances:
        em = eval_host.to_mesh()
        try:
            eval_verts = len(em.vertices)
            eval_polys = len(em.polygons)
        finally:
            eval_host.to_mesh_clear()
    else:
        for inst in depsgraph.object_instances:
            if inst.is_instance and inst.parent is not None and inst.parent.original == host_obj:
                if inst.object.type == "MESH" and inst.object.data is not None:
                    eval_verts += len(inst.object.data.vertices)
                    eval_polys += len(inst.object.data.polygons)

    return {
        "ok": True,
        "host_object_name": host_obj.name,
        "requested_count": req_count,
        "placed_count": placed_count,
        "rejected_by_field": rejected_by_field,
        "rejected_by_spacing": rejected_by_spacing,
        "bounds_min": out_min,
        "bounds_max": out_max,
        "evaluated_verts": int(eval_verts),
        "evaluated_polys": int(eval_polys),
        "realize_instances": bool(realize_instances),
    }
