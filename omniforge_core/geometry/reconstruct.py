"""Universal 2D-to-3D mathematical reconstruction engine for OmniForge (Blender 5.3.1).

Provides three pure-numpy + bpy reconstruction primitives:
1. Vectorized 2D Signed Distance Field from arbitrary binary masks (Jump Flooding + 1).
2. Multi-view orthographic Visual Hull / Silhouette Carving into watertight all-quad meshes.
3. Watertight manifold 3D heightfield relief generation (single/double-sided, masked or full).
4. Orthogonal multi-view relief projection onto arbitrary 3D meshes.
"""

from __future__ import annotations

import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..textures.forge import extract_alpha_cutout, read_png_rgba
from .sdf_engine import (
    DEFAULT_MAX_VOXELS,
    SDFMemoryGuardError,
    _bake_modifiers_via_depsgraph,
    _recalc_normals_and_inspect_manifold,
    compute_grid_shape,
    extract_surface_nets_mesh,
)

DEFAULT_MAX_RELIEF_CELLS = 262_144

_CANONICAL_AXES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {
    # view_axis: (right_vec, up_vec, view_dir_toward_camera)
    "-Y": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    "+Y": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "+X": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    "-X": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
    "+Z": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "-Z": ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
}


@dataclass(frozen=True)
class OrthoSilhouetteView:
    """Orthographic silhouette view specification for multi-view Visual Hull carving."""

    image_path: str | Path
    view_axis: str | None = None
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    alpha_threshold: float = 0.5
    flip_u: bool = False
    extract_bg: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OrthoSilhouetteView":
        if not isinstance(data, dict) or "image_path" not in data:
            raise ValueError("Each silhouette view must be a dict containing 'image_path'")
        return cls(
            image_path=data["image_path"],
            view_axis=None if data.get("view_axis") is None else str(data["view_axis"]),
            azimuth_deg=float(data.get("azimuth_deg", 0.0)),
            elevation_deg=float(data.get("elevation_deg", 0.0)),
            alpha_threshold=float(data.get("alpha_threshold", 0.5)),
            flip_u=bool(data.get("flip_u", False)),
            extract_bg=bool(data.get("extract_bg", False)),
        )


def _view_basis(
    view_axis: str | None,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    flip_u: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal (right_vec, up_vec, view_dir) where view_dir points toward the camera."""
    if view_axis is not None:
        key = str(view_axis).strip().upper()
        if key not in _CANONICAL_AXES:
            raise ValueError(f"Unsupported view_axis={view_axis!r}; expected one of {sorted(_CANONICAL_AXES)}")
        r, u, d = _CANONICAL_AXES[key]
        right_vec = np.array(r, dtype=np.float64)
        up_vec = np.array(u, dtype=np.float64)
        view_dir = np.array(d, dtype=np.float64)
    else:
        az = math.radians(float(azimuth_deg))
        el = math.radians(float(elevation_deg))
        cos_el = math.cos(el)
        view_dir = np.array(
            [cos_el * math.sin(az), -cos_el * math.cos(az), math.sin(el)],
            dtype=np.float64,
        )
        view_dir /= max(float(np.linalg.norm(view_dir)), 1e-12)
        if abs(float(view_dir[2])) > 0.999:
            right_vec = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
            right_vec /= max(float(np.linalg.norm(right_vec)), 1e-12)
            up_vec = np.cross(view_dir, right_vec)
            up_vec /= max(float(np.linalg.norm(up_vec)), 1e-12)
        else:
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            right_vec = np.cross(world_up, view_dir)
            right_vec /= max(float(np.linalg.norm(right_vec)), 1e-12)
            up_vec = np.cross(view_dir, right_vec)
            up_vec /= max(float(np.linalg.norm(up_vec)), 1e-12)

    if flip_u:
        right_vec = -right_vec
    return right_vec, up_vec, view_dir


def _jfa_euclidean_distance(seeds: np.ndarray) -> np.ndarray:
    """Compute 2D Euclidean distance to nearest True pixel in `seeds` via vectorized JFA+1 (pure numpy)."""
    h, w = seeds.shape
    yy = np.arange(h, dtype=np.int32)[:, None]
    xx = np.arange(w, dtype=np.int32)[None, :]

    seed_y = np.where(seeds, np.broadcast_to(yy, (h, w)), np.int32(-1)).astype(np.int32)
    seed_x = np.where(seeds, np.broadcast_to(xx, (h, w)), np.int32(-1)).astype(np.int32)
    best_d2 = np.where(seeds, np.float32(0.0), np.float32(np.inf)).astype(np.float32)

    max_dim = max(h, w)
    if max_dim <= 1:
        return np.sqrt(best_d2).astype(np.float32)

    step = 1 << (max_dim - 1).bit_length()
    steps: list[int] = []
    while step >= 1:
        steps.append(step)
        step >>= 1
    # JFA+1 refinement pass eliminates rare jump-flooding Voronoi artifacts
    steps.append(1)

    offsets_unit = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for s in steps:
        for oy, ox in offsets_unit:
            dy = oy * s
            dx = ox * s
            if abs(dy) >= h or abs(dx) >= w:
                continue

            if dy >= 0:
                src_y = slice(0, h - dy)
                dst_y = slice(dy, h)
            else:
                src_y = slice(-dy, h)
                dst_y = slice(0, h + dy)

            if dx >= 0:
                src_x = slice(0, w - dx)
                dst_x = slice(dx, w)
            else:
                src_x = slice(-dx, w)
                dst_x = slice(0, w + dx)

            cand_sy = seed_y[src_y, src_x]
            valid = cand_sy >= 0
            if not np.any(valid):
                continue

            cand_sx = seed_x[src_y, src_x]
            dy_f = (yy[dst_y, :] - cand_sy).astype(np.float32)
            dx_f = (xx[:, dst_x] - cand_sx).astype(np.float32)
            cand_d2 = dy_f * dy_f + dx_f * dx_f

            dst_d2 = best_d2[dst_y, dst_x]
            better = valid & (cand_d2 < dst_d2)
            if np.any(better):
                dst_d2[better] = cand_d2[better]
                seed_y[dst_y, dst_x][better] = cand_sy[better]
                seed_x[dst_y, dst_x][better] = cand_sx[better]

    return np.sqrt(best_d2).astype(np.float32)


def compute_2d_mask_sdf(mask: np.ndarray, *, pixel_size: float = 1.0) -> np.ndarray:
    """Compute vectorized 2D Signed Distance Field from a boolean silhouette mask.

    Negative values lie inside `mask` (True), positive values lie outside (False),
    with the zero-crossing centered halfway between adjacent inside/outside pixels.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 1:
        raise ValueError(f"mask must be a non-empty 2D boolean array, got shape {m.shape}")
    px = float(pixel_size)
    if not math.isfinite(px) or px <= 0.0:
        raise ValueError(f"pixel_size must be finite and > 0, got {pixel_size!r}")

    h, w = m.shape
    diag = float(math.hypot(h, w))
    if np.all(m):
        return np.full((h, w), -diag * px, dtype=np.float32)
    if not np.any(m):
        return np.full((h, w), diag * px, dtype=np.float32)

    d_out = _jfa_euclidean_distance(m)
    d_in = _jfa_euclidean_distance(~m)
    sdf_px = np.where(m, -(d_in - np.float32(0.5)), d_out - np.float32(0.5)).astype(np.float32)
    return (sdf_px * np.float32(px)).astype(np.float32)


def _bilinear_sample_2d(grid: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Vectorized clamped bilinear interpolation on a 2D float32 array (H, W)."""
    h, w = grid.shape
    px_c = np.clip(px, np.float32(0.0), np.float32(w - 1))
    py_c = np.clip(py, np.float32(0.0), np.float32(h - 1))

    x0 = np.floor(px_c).astype(np.int32)
    y0 = np.floor(py_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    fx = (px_c - x0.astype(np.float32)).astype(np.float32)
    fy = (py_c - y0.astype(np.float32)).astype(np.float32)

    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]

    top = v00 * (np.float32(1.0) - fx) + v10 * fx
    bot = v01 * (np.float32(1.0) - fx) + v11 * fx
    return (top * (np.float32(1.0) - fy) + bot * fy).astype(np.float32)


def _resample_2d(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Bilinearly resample a 2D float32 array to (target_h, target_w)."""
    src_h, src_w = img.shape
    if src_h == target_h and src_w == target_w:
        return img.astype(np.float32, copy=True)
    xs = np.linspace(0.0, float(src_w - 1), target_w, dtype=np.float32)
    ys = np.linspace(0.0, float(src_h - 1), target_h, dtype=np.float32)
    px, py = np.meshgrid(xs, ys, indexing="xy")
    return _bilinear_sample_2d(img.astype(np.float32), px, py)


def _gaussian_smooth_2d(arr: np.ndarray, passes: int) -> np.ndarray:
    """Vectorized 3x3 edge-clamped Gaussian smoothing."""
    out = arr.astype(np.float32, copy=True)
    for _ in range(int(passes)):
        padded = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        out = (
            padded[0:-2, 0:-2]
            + 2.0 * padded[0:-2, 1:-1]
            + padded[0:-2, 2:]
            + 2.0 * padded[1:-1, 0:-2]
            + 4.0 * padded[1:-1, 1:-1]
            + 2.0 * padded[1:-1, 2:]
            + padded[2:, 0:-2]
            + 2.0 * padded[2:, 1:-1]
            + padded[2:, 2:]
        ) * np.float32(1.0 / 16.0)
    return out


def _load_view_mask(view: OrthoSilhouetteView) -> np.ndarray:
    src = Path(view.image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Silhouette image not found: {src}")
    if view.extract_bg:
        with tempfile.TemporaryDirectory(prefix="omniforge_hull_bg_") as td:
            cutout_png = Path(td) / "cutout.png"
            extract_alpha_cutout(src, cutout_png)
            rgba = read_png_rgba(cutout_png)
    else:
        rgba = read_png_rgba(src)
    mask = rgba[:, :, 3] >= float(view.alpha_threshold)
    if not np.any(mask):
        raise ValueError(f"Silhouette view {src} produced an empty mask at alpha_threshold={view.alpha_threshold}")
    return mask


def reconstruct_visual_hull(
    views: Sequence[OrthoSilhouetteView | dict[str, Any]],
    *,
    name: str = "VisualHull",
    target_size_xyz: tuple[float, float, float] | list[float] | None = None,
    target_height_m: float = 1.0,
    voxel_size: float = 0.025,
    max_voxels: int = DEFAULT_MAX_VOXELS,
    auto_align: bool = True,
    smooth_iterations: int = 1,
    decimate_ratio: float | None = None,
    collection: Any = None,
    bpy_mod: Any = None,
) -> dict[str, Any]:
    """Carve a watertight 3D mesh from >=2 orthographic 2D silhouettes via 2D-SDF Visual Hull intersection."""
    t0 = time.perf_counter()
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    parsed_views: list[OrthoSilhouetteView] = [
        v if isinstance(v, OrthoSilhouetteView) else OrthoSilhouetteView.from_dict(v)
        for v in (views or ())
    ]
    if len(parsed_views) < 2:
        raise ValueError(f"reconstruct_visual_hull requires at least 2 views, got {len(parsed_views)}")

    vs = float(voxel_size)
    if not math.isfinite(vs) or vs <= 0.0:
        raise SDFMemoryGuardError(f"voxel_size must be finite and > 0, got {voxel_size!r}")

    bases = [
        _view_basis(v.view_axis, v.azimuth_deg, v.elevation_deg, flip_u=v.flip_u)
        for v in parsed_views
    ]

    # Fail-closed collinearity check
    d0 = bases[0][2]
    max_non_collinear = max(1.0 - abs(float(np.dot(d0, b[2]))) for b in bases[1:])
    if max_non_collinear < 1e-3:
        raise ValueError("All silhouette views are collinear; at least 2 non-collinear view directions are required")

    # Load masks & compute per-view tight bounding boxes
    prepared: list[dict[str, Any]] = []
    for v, (r_vec, u_vec, v_dir) in zip(parsed_views, bases):
        mask = _load_view_mask(v)
        h, w = mask.shape
        ys, xs = np.nonzero(mask)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        if auto_align:
            bw = float(x1 - x0 + 1)
            bh = float(y1 - y0 + 1)
            cx = 0.5 * float(x0 + x1)
            cy = 0.5 * float(y0 + y1)
        else:
            bw = float(w)
            bh = float(h)
            cx = 0.5 * float(w - 1)
            cy = 0.5 * float(h - 1)
        prepared.append(
            {
                "mask": mask,
                "h": h,
                "w": w,
                "bw": bw,
                "bh": bh,
                "cx": cx,
                "cy": cy,
                "r": r_vec,
                "u": u_vec,
                "d": v_dir,
            }
        )

    # Determine world bounding extents (sx, sy, sz)
    if target_size_xyz is not None:
        if len(target_size_xyz) != 3:
            raise ValueError(f"target_size_xyz must have 3 elements, got {target_size_xyz!r}")
        sx, sy, sz = (float(target_size_xyz[0]), float(target_size_xyz[1]), float(target_size_xyz[2]))
        if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
            raise ValueError(f"target_size_xyz elements must be > 0, got {target_size_xyz!r}")
    else:
        sz = float(target_height_m)
        if not math.isfinite(sz) or sz <= 0.0:
            raise ValueError(f"target_height_m must be finite and > 0, got {target_height_m!r}")

        # Accumulate width estimates along X and Y from views whose vertical axis aligns with Z
        wx_num = 0.0
        wx_den = 0.0
        wy_num = 0.0
        wy_den = 0.0
        top_ratios: list[float] = []
        for pv in prepared:
            uz = abs(float(pv["u"][2]))
            rx = abs(float(pv["r"][0]))
            ry = abs(float(pv["r"][1]))
            if uz > 0.5:
                est_w = sz * (pv["bw"] / max(pv["bh"], 1.0))
                if rx > 1e-3:
                    wx_num += rx * est_w
                    wx_den += rx
                if ry > 1e-3:
                    wy_num += ry * est_w
                    wy_den += ry
            elif abs(float(pv["d"][2])) > 0.5:
                # Top/bottom view relates X and Y directly
                top_ratios.append(pv["bw"] / max(pv["bh"], 1.0))

        sx = (wx_num / wx_den) if wx_den > 1e-6 else None
        sy = (wy_num / wy_den) if wy_den > 1e-6 else None
        if sx is None and sy is None:
            sx = sz
            sy = sz
        elif sx is None and sy is not None:
            ratio = top_ratios[0] if top_ratios else 1.0
            sx = sy * ratio
        elif sy is None and sx is not None:
            ratio = top_ratios[0] if top_ratios else 1.0
            sy = sx / max(ratio, 1e-6)
        assert sx is not None and sy is not None

    # Compute padded world bounds and enforce fail-closed max_voxels BEFORE 3D allocation
    pad = max(3.0 * vs, 0.02)
    bmin = (-0.5 * sx - pad, -0.5 * sy - pad, -0.5 * sz - pad)
    bmax = (0.5 * sx + pad, 0.5 * sy + pad, 0.5 * sz + pad)
    nx, ny, nz = compute_grid_shape(bmin, bmax, vs, max_voxels=max_voxels)

    # Precompute 2D SDFs in meters for each view
    for pv in prepared:
        r_vec = pv["r"]
        u_vec = pv["u"]
        proj_u = abs(float(r_vec[0])) * sx + abs(float(r_vec[1])) * sy + abs(float(r_vec[2])) * sz
        proj_v = abs(float(u_vec[0])) * sx + abs(float(u_vec[1])) * sy + abs(float(u_vec[2])) * sz
        m_per_px_u = proj_u / max(pv["bw"], 1.0)
        m_per_px_v = proj_v / max(pv["bh"], 1.0)
        m_per_px = 0.5 * (m_per_px_u + m_per_px_v)
        pv["m_per_px_u"] = np.float32(m_per_px_u)
        pv["m_per_px_v"] = np.float32(m_per_px_v)
        pv["inv_m_per_px_u"] = np.float32(1.0 / max(m_per_px_u, 1e-9))
        pv["inv_m_per_px_v"] = np.float32(1.0 / max(m_per_px_v, 1e-9))
        pv["sdf_2d_m"] = compute_2d_mask_sdf(pv["mask"], pixel_size=m_per_px)

    # Slice-by-slice float32 3D Visual Hull SDF intersection (no peak RAM doubling)
    origin = np.array(bmin, dtype=np.float32)
    xs_grid = origin[0] + np.arange(nx, dtype=np.float32) * np.float32(vs)
    ys_grid = origin[1] + np.arange(ny, dtype=np.float32) * np.float32(vs)
    zs_grid = origin[2] + np.arange(nz, dtype=np.float32) * np.float32(vs)
    xx, yy = np.meshgrid(xs_grid, ys_grid, indexing="ij")

    field = np.empty((nx, ny, nz), dtype=np.float32)
    for iz in range(nz):
        z_val = zs_grid[iz]
        slice_sdf: np.ndarray | None = None
        for pv in prepared:
            r_vec = pv["r"]
            u_vec = pv["u"]
            u_coord = xx * np.float32(r_vec[0]) + yy * np.float32(r_vec[1]) + z_val * np.float32(r_vec[2])
            v_coord = xx * np.float32(u_vec[0]) + yy * np.float32(u_vec[1]) + z_val * np.float32(u_vec[2])

            px = np.float32(pv["cx"]) + u_coord * pv["inv_m_per_px_u"]
            py = np.float32(pv["cy"]) - v_coord * pv["inv_m_per_px_v"]

            sampled = _bilinear_sample_2d(pv["sdf_2d_m"], px, py)

            # Out-of-frame distance guarantees watertight closure outside image border
            dx_out = np.maximum(np.float32(0.0), np.maximum(-px, px - np.float32(pv["w"] - 1))) * pv["m_per_px_u"]
            dy_out = np.maximum(np.float32(0.0), np.maximum(-py, py - np.float32(pv["h"] - 1))) * pv["m_per_px_v"]
            out_dist = np.hypot(dx_out, dy_out).astype(np.float32)
            view_sdf = sampled + out_dist

            if slice_sdf is None:
                slice_sdf = view_sdf
            else:
                np.maximum(slice_sdf, view_sdf, out=slice_sdf)

        assert slice_sdf is not None
        field[:, :, iz] = slice_sdf

    verts, quads = extract_surface_nets_mesh(field, origin, vs)
    if verts.shape[0] == 0 or quads.shape[0] == 0:
        raise ValueError("Multi-view silhouette intersection produced an empty volume")
    if not np.all(np.isfinite(verts)):
        raise RuntimeError("Visual hull Surface Nets produced non-finite vertices")

    mesh = bpy_mod.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts.tolist(), [], quads.tolist())
    mesh.update(calc_edges=True)

    obj = bpy_mod.data.objects.new(name, mesh)
    obj["forge_role"] = "render_primary"
    target_col = collection if collection is not None else bpy_mod.context.scene.collection
    target_col.objects.link(obj)

    if int(smooth_iterations) > 0:
        mod = obj.modifiers.new(name="VisualHull_Smooth", type="CORRECTIVE_SMOOTH")
        mod.iterations = int(smooth_iterations)
        mod.factor = 0.5
        mod.smooth_type = "SIMPLE"

    if decimate_ratio is not None:
        dr = float(decimate_ratio)
        if not math.isfinite(dr) or dr <= 0.0 or dr > 1.0:
            raise ValueError(f"decimate_ratio must be in (0, 1], got {decimate_ratio!r}")
        if dr < 1.0:
            mod = obj.modifiers.new(name="VisualHull_Decimate", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = dr

    if obj.modifiers:
        _bake_modifiers_via_depsgraph(obj, bpy_mod)

    is_watertight, non_manifold_edges = _recalc_normals_and_inspect_manifold(
        obj.data,
        recalc_normals=True,
        bpy_mod=bpy_mod,
    )

    if len(obj.data.polygons) > 0:
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()
    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    n_v = len(obj.data.vertices)
    co_buf = np.empty(n_v * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co_buf)
    co_arr = co_buf.reshape((n_v, 3))
    out_min = [float(x) for x in co_arr.min(axis=0)]
    out_max = [float(x) for x in co_arr.max(axis=0)]

    return {
        "ok": True,
        "object_name": obj.name,
        "mesh_name": obj.data.name,
        "view_count": len(parsed_views),
        "grid_shape": [int(nx), int(ny), int(nz)],
        "verts": int(n_v),
        "polys": int(len(obj.data.polygons)),
        "bounds_min": out_min,
        "bounds_max": out_max,
        "is_watertight_manifold": bool(is_watertight),
        "non_manifold_edges": int(non_manifold_edges),
        "duration_sec": round(time.perf_counter() - t0, 4),
    }


def _resolve_diagonal_pinches(active: np.ndarray) -> np.ndarray:
    """Eliminate 2x2 diagonal checkerboard pinches so boundary vertices are strictly manifold."""
    mask = active.copy()
    h, w = mask.shape
    if h < 2 or w < 2:
        return mask
    for _ in range(8):
        p00 = mask[:-1, :-1]
        p01 = mask[:-1, 1:]
        p10 = mask[1:, :-1]
        p11 = mask[1:, 1:]
        diag_a = p00 & (~p01) & (~p10) & p11
        diag_b = (~p00) & p01 & p10 & (~p11)
        if not (np.any(diag_a) or np.any(diag_b)):
            break
        # Fill one bridge cell in each 2x2 pinch to preserve connectivity and eliminate pinch vertex
        if np.any(diag_a):
            ys, xs = np.nonzero(diag_a)
            mask[ys, xs + 1] = True
        if np.any(diag_b):
            ys, xs = np.nonzero(diag_b)
            mask[ys, xs] = True
    return mask


def reconstruct_heightfield_relief(
    height_image_path: str | Path,
    *,
    name: str = "HeightfieldRelief",
    width_m: float = 1.0,
    height_m: float | None = None,
    relief_depth_m: float = 0.08,
    base_thickness_m: float = 0.02,
    double_sided: bool = False,
    alpha_mask_path: str | Path | None = None,
    alpha_threshold: float = 0.5,
    sample_resolution: tuple[int, int] = (128, 128),
    max_grid_cells: int = DEFAULT_MAX_RELIEF_CELLS,
    normalize_height: bool = True,
    invert_height: bool = False,
    smooth_passes: int = 0,
    orientation: str = "XY",
    collection: Any = None,
    bpy_mod: Any = None,
) -> dict[str, Any]:
    """Build a strictly watertight manifold 3D relief mesh from a 2D height/depth image."""
    t0 = time.perf_counter()
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if not isinstance(sample_resolution, (tuple, list)) or len(sample_resolution) != 2:
        raise ValueError(f"sample_resolution must be a 2-tuple (W, H), got {sample_resolution!r}")
    res_w = int(sample_resolution[0])
    res_h = int(sample_resolution[1])
    if res_w < 2 or res_h < 2:
        raise ValueError(f"sample_resolution must be >= (2, 2), got {(res_w, res_h)}")
    if res_w * res_h > int(max_grid_cells):
        raise SDFMemoryGuardError(
            f"Relief grid {res_w}x{res_h} ({res_w * res_h:,} cells) exceeds max_grid_cells={int(max_grid_cells):,}"
        )

    w_m = float(width_m)
    rd_m = float(relief_depth_m)
    bt_m = float(base_thickness_m)
    if not math.isfinite(w_m) or w_m <= 0.0:
        raise ValueError(f"width_m must be finite and > 0, got {width_m!r}")
    if not math.isfinite(rd_m) or rd_m < 0.0:
        raise ValueError(f"relief_depth_m must be finite and >= 0, got {relief_depth_m!r}")
    if not math.isfinite(bt_m) or bt_m <= 0.0:
        raise ValueError(f"base_thickness_m must be finite and > 0, got {base_thickness_m!r}")

    orient = str(orientation).strip().upper()
    if orient not in ("XY", "XZ", "YZ"):
        raise ValueError(f"orientation must be one of ('XY', 'XZ', 'YZ'), got {orientation!r}")

    h_src = Path(height_image_path)
    if not h_src.is_file():
        raise FileNotFoundError(f"Height image not found: {h_src}")
    rgba = read_png_rgba(h_src)
    src_h, src_w, _ = rgba.shape

    if height_m is None:
        h_m = w_m * (float(src_h) / max(float(src_w), 1.0))
    else:
        h_m = float(height_m)
        if not math.isfinite(h_m) or h_m <= 0.0:
            raise ValueError(f"height_m must be finite and > 0, got {height_m!r}")

    # Luminance heightfield
    lum = (
        np.float32(0.2126) * rgba[:, :, 0]
        + np.float32(0.7152) * rgba[:, :, 1]
        + np.float32(0.0722) * rgba[:, :, 2]
    ).astype(np.float32)

    # Resample height to (res_h + 1, res_w + 1) corners for clean cell vertices
    h_corners = _resample_2d(lum, res_w + 1, res_h + 1)
    if int(smooth_passes) > 0:
        h_corners = _gaussian_smooth_2d(h_corners, int(smooth_passes))

    # Determine active cell mask (res_h, res_w)
    if alpha_mask_path is not None:
        m_src = Path(alpha_mask_path)
        if not m_src.is_file():
            raise FileNotFoundError(f"Alpha mask image not found: {m_src}")
        m_rgba = read_png_rgba(m_src)
        # Use alpha channel if it has transparency, otherwise luminance
        if float(m_rgba[:, :, 3].min()) < 0.999:
            mask_chan = m_rgba[:, :, 3]
        else:
            mask_chan = (
                np.float32(0.2126) * m_rgba[:, :, 0]
                + np.float32(0.7152) * m_rgba[:, :, 1]
                + np.float32(0.0722) * m_rgba[:, :, 2]
            ).astype(np.float32)
        alpha_cells = _resample_2d(mask_chan, res_w, res_h)
        active = alpha_cells >= np.float32(alpha_threshold)
    elif float(rgba[:, :, 3].min()) < 0.999:
        alpha_cells = _resample_2d(rgba[:, :, 3], res_w, res_h)
        active = alpha_cells >= np.float32(alpha_threshold)
    else:
        active = np.ones((res_h, res_w), dtype=bool)

    active = _resolve_diagonal_pinches(active)
    if not np.any(active):
        raise ValueError("Heightfield relief mask contains no active cells")

    # Normalize & optionally invert height using active corners
    used_corners = np.zeros((res_h + 1, res_w + 1), dtype=bool)
    used_corners[:-1, :-1] |= active
    used_corners[:-1, 1:] |= active
    used_corners[1:, :-1] |= active
    used_corners[1:, 1:] |= active

    if normalize_height:
        vals = h_corners[used_corners]
        h_min = float(vals.min())
        h_max = float(vals.max())
        if h_max > h_min + 1e-8:
            h_corners = np.clip((h_corners - np.float32(h_min)) / np.float32(h_max - h_min), 0.0, 1.0)
        else:
            h_corners = np.zeros_like(h_corners, dtype=np.float32)
    else:
        h_corners = np.clip(h_corners, 0.0, 1.0)

    if invert_height:
        h_corners = np.float32(1.0) - h_corners

    # Compact vertex indexing for only used corners (front + back)
    u_ys, u_xs = np.nonzero(used_corners)
    n_used = int(u_ys.size)
    front_idx = np.full((res_h + 1, res_w + 1), -1, dtype=np.int32)
    front_idx[u_ys, u_xs] = np.arange(n_used, dtype=np.int32)
    back_idx = np.where(front_idx >= 0, front_idx + n_used, -1).astype(np.int32)

    x_coords = (-0.5 * w_m + (u_xs.astype(np.float64) / float(res_w)) * w_m).astype(np.float32)
    y_coords = (0.5 * h_m - (u_ys.astype(np.float64) / float(res_h)) * h_m).astype(np.float32)
    h_used = h_corners[u_ys, u_xs]

    z_front = (h_used * np.float32(rd_m)).astype(np.float32)
    if double_sided:
        z_back = -(np.float32(bt_m) + h_used * np.float32(rd_m)).astype(np.float32)
    else:
        z_back = np.full(n_used, -np.float32(bt_m), dtype=np.float32)

    verts_front = np.stack([x_coords, y_coords, z_front], axis=1)
    verts_back = np.stack([x_coords, y_coords, z_back], axis=1)
    verts_all = np.concatenate([verts_front, verts_back], axis=0)

    # Apply proper orthogonal orientation rotation (det = +1 preserves outward winding)
    if orient == "XZ":
        # +90 deg around X: (x, y, z) -> (x, -z, y)
        verts_all = np.stack([verts_all[:, 0], -verts_all[:, 2], verts_all[:, 1]], axis=1)
    elif orient == "YZ":
        # +90 deg around X, then +90 deg around Z: (x, y, z) -> (z, x, y)
        verts_all = np.stack([verts_all[:, 2], verts_all[:, 0], verts_all[:, 1]], axis=1)

    # Vectorized face construction: front, back, and 4 boundary directions
    ay, ax = np.nonzero(active)
    f00 = front_idx[ay, ax]
    f10 = front_idx[ay, ax + 1]
    f11 = front_idx[ay + 1, ax + 1]
    f01 = front_idx[ay + 1, ax]
    front_faces = np.stack([f00, f01, f11, f10], axis=1)

    b00 = back_idx[ay, ax]
    b10 = back_idx[ay, ax + 1]
    b11 = back_idx[ay + 1, ax + 1]
    b01 = back_idx[ay + 1, ax]
    back_faces = np.stack([b00, b10, b11, b01], axis=1)

    face_blocks = [front_faces, back_faces]

    # Top boundary (+Y): cell active and cell above inactive
    padded = np.pad(active, ((1, 1), (1, 1)), mode="constant", constant_values=False)

    top_b = active & (~padded[0:res_h, 1 : res_w + 1])
    if np.any(top_b):
        ty, tx = np.nonzero(top_b)
        face_blocks.append(
            np.stack([front_idx[ty, tx], front_idx[ty, tx + 1], back_idx[ty, tx + 1], back_idx[ty, tx]], axis=1)
        )

    bot_b = active & (~padded[2 : res_h + 2, 1 : res_w + 1])
    if np.any(bot_b):
        by, bx = np.nonzero(bot_b)
        face_blocks.append(
            np.stack(
                [front_idx[by + 1, bx + 1], front_idx[by + 1, bx], back_idx[by + 1, bx], back_idx[by + 1, bx + 1]],
                axis=1,
            )
        )

    left_b = active & (~padded[1 : res_h + 1, 0:res_w])
    if np.any(left_b):
        ly, lx = np.nonzero(left_b)
        face_blocks.append(
            np.stack([front_idx[ly + 1, lx], front_idx[ly, lx], back_idx[ly, lx], back_idx[ly + 1, lx]], axis=1)
        )

    right_b = active & (~padded[1 : res_h + 1, 2 : res_w + 2])
    if np.any(right_b):
        ry, rx = np.nonzero(right_b)
        face_blocks.append(
            np.stack(
                [front_idx[ry, rx + 1], front_idx[ry + 1, rx + 1], back_idx[ry + 1, rx + 1], back_idx[ry, rx + 1]],
                axis=1,
            )
        )

    faces_all = np.concatenate(face_blocks, axis=0)
    if not np.all(np.isfinite(verts_all)):
        raise RuntimeError("Heightfield relief produced non-finite vertices")

    mesh = bpy_mod.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts_all.tolist(), [], faces_all.tolist())
    mesh.update(calc_edges=True)

    # Assign clean (0..1, 0..1) UVs per vertex index
    u_vert = np.concatenate([u_xs / float(res_w), u_xs / float(res_w)]).astype(np.float32)
    v_vert = np.concatenate([1.0 - (u_ys / float(res_h)), 1.0 - (u_ys / float(res_h))]).astype(np.float32)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    n_loops = len(mesh.loops)
    loop_vidx = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vidx)
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_flat[0::2] = u_vert[loop_vidx]
    uv_flat[1::2] = v_vert[loop_vidx]
    uv_layer.data.foreach_set("uv", uv_flat.tolist())

    is_watertight, non_manifold_edges = _recalc_normals_and_inspect_manifold(
        mesh,
        recalc_normals=False,
        bpy_mod=bpy_mod,
    )

    obj = bpy_mod.data.objects.new(name, mesh)
    obj["forge_role"] = "render_primary"
    target_col = collection if collection is not None else bpy_mod.context.scene.collection
    target_col.objects.link(obj)

    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    out_min = [float(x) for x in verts_all.min(axis=0)]
    out_max = [float(x) for x in verts_all.max(axis=0)]

    return {
        "ok": True,
        "object_name": obj.name,
        "mesh_name": mesh.name,
        "active_cells": int(np.count_nonzero(active)),
        "grid_resolution": [res_w, res_h],
        "verts": int(len(mesh.vertices)),
        "polys": int(len(mesh.polygons)),
        "bounds_min": out_min,
        "bounds_max": out_max,
        "orientation": orient,
        "double_sided": bool(double_sided),
        "is_watertight_manifold": bool(is_watertight),
        "non_manifold_edges": int(non_manifold_edges),
        "has_nan": False,
        "duration_sec": round(time.perf_counter() - t0, 4),
    }


def project_relief_onto_mesh(
    obj: Any,
    relief_maps: Sequence[dict[str, Any]],
    *,
    strength_m: float = 0.04,
    mid_level: float = 0.5,
    normal_dot_min: float = 0.15,
    normal_power: float = 1.5,
    smooth_falloff: bool = True,
    bpy_mod: Any = None,
) -> dict[str, Any]:
    """Project one or more orthographic 2D relief/height maps onto an arbitrary 3D MESH along vertex normals."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if obj is None or getattr(obj, "type", None) != "MESH" or obj.data is None:
        raise ValueError("project_relief_onto_mesh requires a valid MESH object")
    maps = list(relief_maps or ())
    if not maps:
        raise ValueError("project_relief_onto_mesh requires at least one relief_maps entry")

    mesh = obj.data
    n_v = len(mesh.vertices)
    if n_v == 0:
        raise ValueError(f"Object {obj.name!r} has no vertices")

    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    co_buf = np.empty(n_v * 3, dtype=np.float32)
    n_buf = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co_buf)
    mesh.vertices.foreach_get("normal", n_buf)
    local_co = co_buf.reshape((n_v, 3)).astype(np.float64)
    local_n = n_buf.reshape((n_v, 3)).astype(np.float64)

    mw = np.array(obj.matrix_world, dtype=np.float64)
    rot_scale = mw[:3, :3]
    trans = mw[:3, 3]
    world_co = local_co @ rot_scale.T + trans[None, :]

    try:
        normal_mat = np.linalg.inv(rot_scale).T
    except np.linalg.LinAlgError:
        normal_mat = rot_scale
    world_n = local_n @ normal_mat.T
    n_lens = np.linalg.norm(world_n, axis=1, keepdims=True)
    world_n = np.where(n_lens > 1e-12, world_n / np.maximum(n_lens, 1e-12), 0.0)

    bmin = world_co.min(axis=0)
    bmax = world_co.max(axis=0)
    center = 0.5 * (bmin + bmax)
    ext = np.maximum(bmax - bmin, 1e-6)
    rel_co = world_co - center[None, :]

    nd_min = float(normal_dot_min)
    nd_pow = max(0.1, float(normal_power))
    total_disp = np.zeros(n_v, dtype=np.float64)

    for entry in maps:
        if not isinstance(entry, dict) or "image_path" not in entry:
            raise ValueError("Each relief_maps entry must be a dict with 'image_path'")
        img_path = Path(entry["image_path"])
        if not img_path.is_file():
            raise FileNotFoundError(f"Relief map image not found: {img_path}")
        rgba = read_png_rgba(img_path)
        h_img = (
            np.float32(0.2126) * rgba[:, :, 0]
            + np.float32(0.7152) * rgba[:, :, 1]
            + np.float32(0.0722) * rgba[:, :, 2]
        ).astype(np.float32)
        ih, iw = h_img.shape

        r_vec, u_vec, v_dir = _view_basis(
            entry.get("view_axis"),
            float(entry.get("azimuth_deg", 0.0)),
            float(entry.get("elevation_deg", 0.0)),
            flip_u=bool(entry.get("flip_u", False)),
        )
        m_strength = float(entry.get("strength_m", strength_m))
        m_mid = float(entry.get("mid_level", mid_level))

        proj_u = abs(float(r_vec[0])) * ext[0] + abs(float(r_vec[1])) * ext[1] + abs(float(r_vec[2])) * ext[2]
        proj_v = abs(float(u_vec[0])) * ext[0] + abs(float(u_vec[1])) * ext[1] + abs(float(u_vec[2])) * ext[2]

        u_norm = (rel_co @ r_vec) / max(proj_u, 1e-6) + 0.5
        v_norm = 0.5 - (rel_co @ u_vec) / max(proj_v, 1e-6)

        px = (u_norm * float(iw - 1)).astype(np.float32)
        py = (v_norm * float(ih - 1)).astype(np.float32)
        h_sampled = _bilinear_sample_2d(h_img, px, py).astype(np.float64)

        dots = world_n @ v_dir
        t = np.clip((dots - nd_min) / max(1.0 - nd_min, 1e-6), 0.0, 1.0)
        if smooth_falloff:
            t = t * t * (3.0 - 2.0 * t)
        weight = np.where(dots > nd_min, np.power(t, nd_pow), 0.0)

        # Suppress outside-frame projections
        in_frame = (u_norm >= 0.0) & (u_norm <= 1.0) & (v_norm >= 0.0) & (v_norm <= 1.0)
        weight = np.where(in_frame, weight, 0.0)

        total_disp += weight * (h_sampled - m_mid) * m_strength

    new_world = world_co + world_n * total_disp[:, None]
    inv_mw = np.linalg.inv(mw)
    new_local = (new_world @ inv_mw[:3, :3].T + inv_mw[:3, 3][None, :]).astype(np.float32)

    has_nan = bool(not np.all(np.isfinite(new_local)))
    if not has_nan:
        mesh.vertices.foreach_set("co", new_local.ravel().tolist())
        mesh.update()
        if getattr(bpy_mod.context, "view_layer", None) is not None:
            bpy_mod.context.view_layer.update()

    abs_disp = np.abs(total_disp)
    displaced_vertices = int(np.count_nonzero(abs_disp > 1e-6))
    return {
        "ok": not has_nan,
        "object_name": str(obj.name),
        "vertex_count": int(n_v),
        "displaced_vertices": displaced_vertices,
        "mean_displacement_m": round(float(np.mean(abs_disp)), 6),
        "max_displacement_m": round(float(np.max(abs_disp)), 6),
        "has_nan": has_nan,
    }
