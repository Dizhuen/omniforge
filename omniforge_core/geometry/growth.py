"""Universal 3D Space Colonization branching growth engine (Runions et al.) for Blender 5.3.1."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class SpaceColonizationResult:
    nodes: np.ndarray  # (M, 3) float32
    parents: np.ndarray  # (M,) int32 (-1 for roots)
    radii: np.ndarray  # (M,) float32
    iterations: int
    attractors_total: int
    attractors_remaining: int
    branch_count: int
    has_nan: bool


def sample_points_in_volume(
    bounds_min: tuple[float, float, float] | list[float],
    bounds_max: tuple[float, float, float] | list[float],
    count: int,
    *,
    shape: str = "box",
    seed: int = 0,
) -> np.ndarray:
    """Deterministically sample ``count`` 3D points inside a box, ellipsoid, or ellipsoidal shell."""
    n = int(count)
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    if bmin.shape != (3,) or bmax.shape != (3,):
        raise ValueError("bounds_min and bounds_max must be 3-element sequences")
    if np.any(bmax <= bmin):
        raise ValueError(f"Degenerate bounds: {bounds_min}..{bounds_max}")

    rng = np.random.default_rng(int(seed))
    shape_l = str(shape).strip().lower()

    if shape_l == "box":
        pts = rng.uniform(bmin, bmax, size=(n, 3))
        return pts.astype(np.float32)

    if shape_l in ("ellipsoid", "shell"):
        center = 0.5 * (bmin + bmax)
        radii = 0.5 * (bmax - bmin)
        dirs = rng.normal(size=(n, 3))
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        dirs = dirs / norms
        if shape_l == "ellipsoid":
            u = rng.uniform(0.0, 1.0, size=(n, 1))
            rad_scale = np.cbrt(u)
        else:
            rad_scale = rng.uniform(0.85, 1.0, size=(n, 1))
        pts = center + dirs * (rad_scale * radii)
        return pts.astype(np.float32)

    raise ValueError(f"Unsupported volume shape {shape!r}; expected 'box', 'ellipsoid', or 'shell'")


def sample_points_on_surface(
    objs: Iterable[Any],
    count: int,
    *,
    offset: float = 0.0,
    normal_z_min: float = -1.0,
    seed: int = 0,
) -> np.ndarray:
    """Sample ``count`` world-space points uniformly by area over arbitrary Blender MESH objects."""
    n = int(count)
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    import bmesh  # type: ignore
    import bpy as _bpy  # type: ignore

    if getattr(_bpy.context, "view_layer", None) is not None:
        _bpy.context.view_layer.update()

    tris_v0: list[list[float]] = []
    tris_v1: list[list[float]] = []
    tris_v2: list[list[float]] = []
    tris_n: list[list[float]] = []
    tris_area: list[float] = []

    nz_min = float(normal_z_min)
    for obj in objs:
        if obj is None or getattr(obj, "type", None) != "MESH" or obj.data is None:
            continue
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.transform(obj.matrix_world)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.normal_update()
            for f in bm.faces:
                if len(f.verts) != 3:
                    continue
                area = float(f.calc_area())
                if area <= 1e-12:
                    continue
                fn = f.normal
                if float(fn.z) < nz_min:
                    continue
                v0, v1, v2 = f.verts[0].co, f.verts[1].co, f.verts[2].co
                tris_v0.append([float(v0.x), float(v0.y), float(v0.z)])
                tris_v1.append([float(v1.x), float(v1.y), float(v1.z)])
                tris_v2.append([float(v2.x), float(v2.y), float(v2.z)])
                tris_n.append([float(fn.x), float(fn.y), float(fn.z)])
                tris_area.append(area)
        finally:
            bm.free()

    if not tris_area:
        return np.zeros((0, 3), dtype=np.float32)

    areas = np.asarray(tris_area, dtype=np.float64)
    probs = areas / areas.sum()
    rng = np.random.default_rng(int(seed))
    tri_idx = rng.choice(len(tris_area), size=n, replace=True, p=probs)

    v0_arr = np.asarray(tris_v0, dtype=np.float64)[tri_idx]
    v1_arr = np.asarray(tris_v1, dtype=np.float64)[tri_idx]
    v2_arr = np.asarray(tris_v2, dtype=np.float64)[tri_idx]
    n_arr = np.asarray(tris_n, dtype=np.float64)[tri_idx]

    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=(n, 1)))
    r2 = rng.uniform(0.0, 1.0, size=(n, 1))
    pts = (1.0 - r1) * v0_arr + (r1 * (1.0 - r2)) * v1_arr + (r1 * r2) * v2_arr
    if abs(float(offset)) > 0.0:
        pts = pts + n_arr * float(offset)
    return pts.astype(np.float32)


def _build_world_bvh(objs: Iterable[Any]) -> tuple[Any | None, tuple[np.ndarray, np.ndarray] | None]:
    """Build a single combined world-space BVHTree from arbitrary MESH objects."""
    mesh_objs = [o for o in objs if o is not None and getattr(o, "type", None) == "MESH" and o.data is not None]
    if not mesh_objs:
        return None, None

    import bmesh  # type: ignore
    import bpy as _bpy  # type: ignore
    from mathutils.bvhtree import BVHTree  # type: ignore

    if getattr(_bpy.context, "view_layer", None) is not None:
        _bpy.context.view_layer.update()

    verts_all: list[tuple[float, float, float]] = []
    polys_all: list[tuple[int, int, int]] = []
    offset = 0

    for obj in mesh_objs:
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
        return None, None

    arr = np.asarray(verts_all, dtype=np.float32)
    bvh = BVHTree.FromPolygons(verts_all, polys_all, all_triangles=True)
    return bvh, (arr.min(axis=0), arr.max(axis=0))


def _is_point_inside_bvh(bvh: Any, pt_vec: Any, bmin: np.ndarray, bmax: np.ndarray, ray_dirs: list[Any]) -> bool:
    if (
        pt_vec.x < float(bmin[0]) - 1e-4
        or pt_vec.x > float(bmax[0]) + 1e-4
        or pt_vec.y < float(bmin[1]) - 1e-4
        or pt_vec.y > float(bmax[1]) + 1e-4
        or pt_vec.z < float(bmin[2]) - 1e-4
        or pt_vec.z > float(bmax[2]) + 1e-4
    ):
        return False
    votes = 0
    for rdir in ray_dirs:
        origin = pt_vec
        hits = 0
        for _ in range(32):
            loc, _norm, _idx, _dist = bvh.ray_cast(origin, rdir)
            if loc is None:
                break
            hits += 1
            origin = loc + rdir * 1e-4
        if (hits & 1) == 1:
            votes += 1
        if votes >= 2:
            return True
    return votes >= 2


def _deflect_around_obstacle(
    parent_pos: np.ndarray,
    direction: np.ndarray,
    step_size: float,
    obs_bvh: Any,
    obs_bounds: tuple[np.ndarray, np.ndarray],
    clearance: float,
    vec_cls: Any,
    ray_dirs: list[Any],
    existing_nodes: np.ndarray | None = None,
    min_dup_d2: float = 0.0,
) -> np.ndarray | None:
    """Return a clearance-safe candidate point around obstacles, or None if blocked."""
    p0 = vec_cls((float(parent_pos[0]), float(parent_pos[1]), float(parent_pos[2])))

    def _segment_is_clear(cand_np: np.ndarray) -> bool:
        delta = cand_np - parent_pos
        seg_len = float(np.linalg.norm(delta))
        if seg_len < 1e-6:
            return False
        seg_dir = vec_cls((float(delta[0] / seg_len), float(delta[1] / seg_len), float(delta[2] / seg_len)))
        hit_loc, _hn, _hi, hit_dist = obs_bvh.ray_cast(p0, seg_dir, seg_len + clearance)
        if hit_loc is not None and hit_dist is not None and float(hit_dist) <= seg_len + clearance * 0.5:
            return False
        cand_v = vec_cls((float(cand_np[0]), float(cand_np[1]), float(cand_np[2])))
        if _is_point_inside_bvh(obs_bvh, cand_v, obs_bounds[0], obs_bounds[1], ray_dirs):
            return False
        _nl, _nn, _ni, ndist = obs_bvh.find_nearest(cand_v)
        if ndist is not None and float(ndist) < clearance:
            return False
        # Also verify midpoint of segment does not clip inside obstacle
        mid_np = 0.5 * (parent_pos + cand_np)
        mid_v = vec_cls((float(mid_np[0]), float(mid_np[1]), float(mid_np[2])))
        if _is_point_inside_bvh(obs_bvh, mid_v, obs_bounds[0], obs_bounds[1], ray_dirs):
            return False
        _ml, _mn, _mi, mdist = obs_bvh.find_nearest(mid_v)
        if mdist is not None and float(mdist) < clearance * 0.5:
            return False
        return True

    base_cand = parent_pos + direction * step_size
    if _segment_is_clear(base_cand):
        return base_cand

    # Determine obstacle normal from ray hit or nearest point
    d_vec = vec_cls((float(direction[0]), float(direction[1]), float(direction[2])))
    hit_loc, hit_norm, _hi, _hd = obs_bvh.ray_cast(p0, d_vec, step_size + clearance * 2.0)
    if hit_norm is None:
        _nl, hit_norm, _ni, _nd = obs_bvh.find_nearest(
            vec_cls((float(base_cand[0]), float(base_cand[1]), float(base_cand[2])))
        )
    if hit_norm is None:
        return None

    n_np = np.array([float(hit_norm.x), float(hit_norm.y), float(hit_norm.z)], dtype=np.float64)
    n_len = float(np.linalg.norm(n_np))
    if n_len < 1e-8:
        return None
    n_np /= n_len
    if float(np.dot(n_np, direction)) > 0.0:
        n_np = -n_np

    # Build orthonormal basis (t1, t2) tangent to obstacle surface
    tang = direction - float(np.dot(direction, n_np)) * n_np
    t_len = float(np.linalg.norm(tang))
    if t_len < 1e-5:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n_np[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        t1 = np.cross(n_np, ref)
        t1 /= max(float(np.linalg.norm(t1)), 1e-8)
    else:
        t1 = tang / t_len
    t2 = np.cross(n_np, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-8)

    # Try pure tangential slides first so growth wraps cleanly around flat faces without backing off
    candidates = [
        t1,
        0.85 * t1 + 0.5 * t2,
        0.85 * t1 - 0.5 * t2,
        t2,
        -t2,
        t1 + 0.25 * n_np,
        0.75 * t1 + 0.5 * t2 + 0.25 * n_np,
        0.75 * t1 - 0.5 * t2 + 0.25 * n_np,
        t2 + 0.35 * n_np,
        -t2 + 0.35 * n_np,
        -t1 + 0.35 * n_np,
        n_np,
    ]
    for cdir in candidates:
        clen = float(np.linalg.norm(cdir))
        if clen < 1e-6:
            continue
        cand_pt = parent_pos + (cdir / clen) * step_size
        if existing_nodes is not None and min_dup_d2 > 0.0:
            if float(np.min(np.sum((existing_nodes - cand_pt[None, :]) ** 2, axis=1))) < min_dup_d2:
                continue
        if _segment_is_clear(cand_pt):
            return cand_pt
    return None


def generate_space_colonization(
    attractors: np.ndarray | list[list[float]],
    roots: np.ndarray | list[list[float]] | list[tuple[float, float, float]],
    *,
    influence_radius: float = 1.5,
    kill_radius: float = 0.25,
    step_size: float = 0.15,
    max_iterations: int = 120,
    max_nodes: int = 4000,
    obstacle_objs: Iterable[Any] = (),
    obstacle_clearance: float = 0.05,
    surface_target_objs: Iterable[Any] = (),
    surface_adhesion: float = 0.0,
    surface_offset: float = 0.0,
    tropism_vec: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tropism_weight: float = 0.0,
    base_radius: float = 0.08,
    tip_radius: float = 0.01,
    radius_exponent: float = 2.2,
    seed: int = 0,
) -> SpaceColonizationResult:
    """Universal 3D Space Colonization branching generator with obstacle avoidance and surface adhesion."""
    att = np.asarray(attractors, dtype=np.float64)
    if att.ndim != 2 or att.shape[1] != 3:
        raise ValueError(f"attractors must have shape (N, 3), got {att.shape}")
    rts = np.asarray(roots, dtype=np.float64)
    if rts.ndim == 1 and rts.shape[0] == 3:
        rts = rts.reshape(1, 3)
    if rts.ndim != 2 or rts.shape[1] != 3 or rts.shape[0] == 0:
        raise ValueError(f"roots must have shape (R, 3) with R >= 1, got {rts.shape}")

    inf_r = float(influence_radius)
    kill_r = float(kill_radius)
    step = float(step_size)
    if inf_r <= 0.0 or kill_r <= 0.0 or step <= 0.0:
        raise ValueError("influence_radius, kill_radius, and step_size must be > 0")
    if int(max_nodes) < rts.shape[0]:
        raise ValueError("max_nodes must be >= number of roots")

    adhesion = max(0.0, min(1.0, float(surface_adhesion)))
    clearance = max(0.0, float(obstacle_clearance))
    surf_offset = float(surface_offset)
    trop = np.asarray(tropism_vec, dtype=np.float64)
    if trop.shape != (3,):
        raise ValueError("tropism_vec must be a 3-element sequence")
    t_weight = float(tropism_weight)

    obs_bvh, obs_bounds = _build_world_bvh(obstacle_objs)
    surf_bvh, _surf_bounds = _build_world_bvh(surface_target_objs)

    vec_cls = None
    ray_dirs: list[Any] = []
    if obs_bvh is not None or surf_bvh is not None:
        from mathutils import Vector  # type: ignore

        vec_cls = Vector
        ray_dirs = [
            Vector((0.57735027, 0.70710678, 0.40824829)).normalized(),
            Vector((-0.40824829, 0.57735027, 0.70710678)).normalized(),
            Vector((0.70710678, -0.40824829, 0.57735027)).normalized(),
        ]

    rng = np.random.default_rng(int(seed))

    node_list: list[np.ndarray] = [rts[i].copy() for i in range(rts.shape[0])]
    parent_list: list[int] = [-1 for _ in range(rts.shape[0])]

    active_mask = np.ones(att.shape[0], dtype=bool)
    inf_r2 = inf_r * inf_r
    kill_r2 = kill_r * kill_r
    min_dup_d2 = (0.2 * step) ** 2

    iterations_done = 0
    for it in range(int(max_iterations)):
        if len(node_list) >= int(max_nodes):
            break
        active_idx = np.nonzero(active_mask)[0]
        if active_idx.size == 0:
            break

        nodes_arr = np.asarray(node_list, dtype=np.float64)  # (M, 3)
        n_nodes = nodes_arr.shape[0]
        active_att = att[active_idx]  # (A, 3)

        # Vectorized chunked nearest-node lookup for each active attractor
        dir_accum = np.zeros((n_nodes, 3), dtype=np.float64)
        dir_counts = np.zeros(n_nodes, dtype=np.int32)
        killed_local = np.zeros(active_idx.size, dtype=bool)

        chunk = 512
        for c0 in range(0, active_idx.size, chunk):
            c1 = min(active_idx.size, c0 + chunk)
            sub_att = active_att[c0:c1]  # (C, 3)
            # Squared Euclidean distance matrix (C, M)
            diff = sub_att[:, None, :] - nodes_arr[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            nearest_node = np.argmin(d2, axis=1)
            nearest_d2 = d2[np.arange(c1 - c0), nearest_node]

            kill_here = nearest_d2 <= kill_r2
            killed_local[c0:c1] = kill_here

            inf_here = (~kill_here) & (nearest_d2 <= inf_r2)
            if np.any(inf_here):
                sel = np.nonzero(inf_here)[0]
                nn_sel = nearest_node[sel]
                vec_sel = sub_att[sel] - nodes_arr[nn_sel]
                dist_sel = np.sqrt(nearest_d2[sel])[:, None]
                unit_sel = vec_sel / np.maximum(dist_sel, 1e-12)
                np.add.at(dir_accum, nn_sel, unit_sel)
                np.add.at(dir_counts, nn_sel, 1)

        if np.any(killed_local):
            active_mask[active_idx[killed_local]] = False

        influenced = np.nonzero(dir_counts > 0)[0]
        if influenced.size == 0:
            break

        iterations_done = it + 1
        added_this_iter = 0

        for node_i in influenced.tolist():
            if len(node_list) >= int(max_nodes):
                break
            avg_dir = dir_accum[node_i] / float(dir_counts[node_i])
            if t_weight != 0.0:
                avg_dir = avg_dir + t_weight * trop
            # Tiny deterministic jitter to break exact symmetries
            avg_dir = avg_dir + rng.normal(0.0, 1e-5, size=3)
            d_norm = float(np.linalg.norm(avg_dir))
            if d_norm < 1e-8:
                continue
            avg_dir /= d_norm

            parent_pos = nodes_arr[node_i]
            if obs_bvh is not None and obs_bounds is not None and vec_cls is not None:
                cur_nodes_np = np.asarray(node_list, dtype=np.float64)
                cand = _deflect_around_obstacle(
                    parent_pos,
                    avg_dir,
                    step,
                    obs_bvh,
                    obs_bounds,
                    clearance,
                    vec_cls,
                    ray_dirs,
                    existing_nodes=cur_nodes_np,
                    min_dup_d2=min_dup_d2,
                )
                if cand is None:
                    continue
            else:
                cand = parent_pos + avg_dir * step

            # Surface adhesion projection
            if surf_bvh is not None and adhesion > 0.0 and vec_cls is not None:
                cv = vec_cls((float(cand[0]), float(cand[1]), float(cand[2])))
                loc, norm, _idx, dist = surf_bvh.find_nearest(cv)
                if loc is not None:
                    loc_np = np.array([float(loc.x), float(loc.y), float(loc.z)], dtype=np.float64)
                    if norm is not None:
                        n_np = np.array([float(norm.x), float(norm.y), float(norm.z)], dtype=np.float64)
                        nl = float(np.linalg.norm(n_np))
                        n_np = (n_np / nl) if nl > 1e-8 else np.zeros(3, dtype=np.float64)
                    else:
                        n_np = np.zeros(3, dtype=np.float64)
                    target_pt = loc_np + n_np * surf_offset
                    cand = (1.0 - adhesion) * cand + adhesion * target_pt

            # Prevent near-duplicate oscillation
            cur_arr = np.asarray(node_list, dtype=np.float64)
            d2_existing = np.sum((cur_arr - cand[None, :]) ** 2, axis=1)
            if float(np.min(d2_existing)) < min_dup_d2:
                continue

            node_list.append(cand)
            parent_list.append(int(node_i))
            added_this_iter += 1

        if added_this_iter == 0:
            break

    nodes_out = np.asarray(node_list, dtype=np.float32)
    parents_out = np.asarray(parent_list, dtype=np.int32)
    n_total = nodes_out.shape[0]

    # Bottom-up Pipe Model / Murray's Law radii
    children: list[list[int]] = [[] for _ in range(n_total)]
    for idx in range(n_total):
        p = int(parents_out[idx])
        if p >= 0:
            children[p].append(idx)

    p_exp = max(1.0, float(radius_exponent))
    raw_r = np.ones(n_total, dtype=np.float64)
    for idx in range(n_total - 1, -1, -1):
        ch = children[idx]
        if ch:
            acc = sum(raw_r[c] ** p_exp for c in ch) + 0.05
            raw_r[idx] = acc ** (1.0 / p_exp)

    r_min = float(np.min(raw_r))
    r_max = float(np.max(raw_r))
    b_rad = float(base_radius)
    t_rad = float(tip_radius)
    if r_max > r_min + 1e-12:
        radii_out = (t_rad + (raw_r - r_min) / (r_max - r_min) * (b_rad - t_rad)).astype(np.float32)
    else:
        radii_out = np.full(n_total, b_rad, dtype=np.float32)

    leaf_count = sum(1 for ch in children if not ch)
    has_nan = bool(not (np.all(np.isfinite(nodes_out)) and np.all(np.isfinite(radii_out))))

    return SpaceColonizationResult(
        nodes=nodes_out,
        parents=parents_out,
        radii=radii_out,
        iterations=iterations_done,
        attractors_total=int(att.shape[0]),
        attractors_remaining=int(np.count_nonzero(active_mask)),
        branch_count=int(leaf_count),
        has_nan=has_nan,
    )


def _decompose_polylines(result: SpaceColonizationResult) -> list[list[int]]:
    """Split tree into continuous polylines following the thickest child at each fork."""
    n = result.nodes.shape[0]
    children: list[list[int]] = [[] for _ in range(n)]
    roots: list[int] = []
    for i in range(n):
        p = int(result.parents[i])
        if p < 0:
            roots.append(i)
        else:
            children[p].append(i)

    polylines: list[list[int]] = []
    queue: list[tuple[int, int | None]] = [(r, None) for r in roots]

    while queue:
        start_node, parent_anchor = queue.pop(0)
        chain: list[int] = []
        if parent_anchor is not None:
            chain.append(parent_anchor)
        cur = start_node
        while True:
            chain.append(cur)
            ch = children[cur]
            if not ch:
                break
            # Sort children by radius descending; continue main trunk on thickest child
            ch_sorted = sorted(ch, key=lambda idx: float(result.radii[idx]), reverse=True)
            for side_child in ch_sorted[1:]:
                queue.append((side_child, cur))
            cur = ch_sorted[0]
        if len(chain) >= 2:
            polylines.append(chain)
    return polylines


def growth_to_blender_curve(
    result: SpaceColonizationResult,
    *,
    name: str = "SpaceColonizationGraph",
    bevel_resolution: int = 4,
    convert_to_mesh: bool = False,
    collection: Any = None,
    bpy_mod: Any = None,
) -> dict[str, Any]:
    """Convert a SpaceColonizationResult into a native Blender 5.3.1 3D CURVE (or baked MESH)."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if result.has_nan:
        raise ValueError("Cannot build Blender curve from SpaceColonizationResult containing NaN/Inf")

    polylines = _decompose_polylines(result)
    if not polylines:
        raise ValueError("SpaceColonizationResult produced no segments (at least 2 connected nodes required)")

    curve_data = bpy_mod.data.curves.new(name=f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 1.0
    curve_data.bevel_resolution = max(0, int(bevel_resolution))
    curve_data.use_fill_caps = True

    for chain in polylines:
        spline = curve_data.splines.new(type="POLY")
        spline.points.add(len(chain) - 1)
        for k, node_idx in enumerate(chain):
            co = result.nodes[node_idx]
            spline.points[k].co = (float(co[0]), float(co[1]), float(co[2]), 1.0)
            spline.points[k].radius = max(1e-5, float(result.radii[node_idx]))

    curve_obj = bpy_mod.data.objects.new(name, curve_data)
    curve_obj["forge_role"] = "render_primary"
    target_col = collection if collection is not None else bpy_mod.context.scene.collection
    target_col.objects.link(curve_obj)

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    final_obj = curve_obj
    if convert_to_mesh:
        depsgraph = bpy_mod.context.evaluated_depsgraph_get()
        eval_obj = curve_obj.evaluated_get(depsgraph)
        mesh_data = bpy_mod.data.meshes.new_from_object(
            eval_obj,
            preserve_all_data_layers=True,
            depsgraph=depsgraph,
        )
        mesh_data.name = f"{name}_Mesh"
        target_col.objects.unlink(curve_obj)
        bpy_mod.data.objects.remove(curve_obj)
        if curve_data.users == 0:
            bpy_mod.data.curves.remove(curve_data)

        mesh_obj = bpy_mod.data.objects.new(name, mesh_data)
        mesh_obj["forge_role"] = "render_primary"
        target_col.objects.link(mesh_obj)
        final_obj = mesh_obj
        if getattr(bpy_mod.context, "view_layer", None) is not None:
            bpy_mod.context.view_layer.update()

    # Inspect evaluated geometry for metrics & NaN check
    depsgraph = bpy_mod.context.evaluated_depsgraph_get()
    eval_final = final_obj.evaluated_get(depsgraph)
    eval_mesh = eval_final.to_mesh()
    try:
        n_verts = len(eval_mesh.vertices)
        n_polys = len(eval_mesh.polygons)
        if n_verts > 0:
            buf = np.empty(n_verts * 3, dtype=np.float32)
            eval_mesh.vertices.foreach_get("co", buf)
            arr = buf.reshape((n_verts, 3))
            has_nan = bool(not np.all(np.isfinite(arr)))
            out_min = [float(x) for x in arr.min(axis=0)]
            out_max = [float(x) for x in arr.max(axis=0)]
        else:
            has_nan = False
            out_min = [0.0, 0.0, 0.0]
            out_max = [0.0, 0.0, 0.0]
    finally:
        eval_final.to_mesh_clear()

    return {
        "ok": True,
        "object_name": final_obj.name,
        "object_type": final_obj.type,
        "node_count": int(result.nodes.shape[0]),
        "spline_count": len(polylines),
        "branch_count": int(result.branch_count),
        "iterations": int(result.iterations),
        "verts": int(n_verts),
        "polys": int(n_polys),
        "bounds_min": out_min,
        "bounds_max": out_max,
        "has_nan": has_nan,
    }
