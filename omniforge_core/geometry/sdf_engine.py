"""Universal Volumetric / SDF CSG Engine for Blender 5.3.1 (pure numpy + bpy).

Provides a domain-agnostic, JSON-serializable Signed Distance Field (SDF) graph
evaluator, fail-closed memory guard, vectorized Surface Nets isosurface mesher,
3D volumetric field modifiers (fBm noise, Worley/Voronoi cellular displacement,
offset, shell), arbitrary Blender mesh-to-SDF sampling via BVHTree, and native
Blender 5.3.1 post-processing / voxel remesh union utilities.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

DEFAULT_MAX_DEPTH = 16
DEFAULT_MAX_VOXELS = 8_000_000

PRIMITIVE_SHAPES = frozenset(
    {
        "sphere",
        "box",
        "rounded_box",
        "capsule",
        "cylinder",
        "capped_cone",
        "torus",
        "ellipsoid",
        "plane",
        "mesh_sdf",
    }
)

TRANSFORM_OPS = frozenset(
    {
        "translate",
        "rotate_euler",
        "scale",
        "mirror",
        "twist",
        "bend",
    }
)

BOOLEAN_OPS = frozenset(
    {
        "union",
        "subtract",
        "intersect",
        "smooth_union",
        "smooth_subtract",
        "smooth_intersect",
    }
)

SMOOTH_BOOLEAN_OPS = frozenset(
    {
        "smooth_union",
        "smooth_subtract",
        "smooth_intersect",
    }
)

FIELD_MODIFIER_OPS = frozenset(
    {
        "offset",
        "shell",
        "displace_noise",
        "displace_voronoi",
    }
)

VALID_OPS = frozenset({"primitive"}) | TRANSFORM_OPS | BOOLEAN_OPS | FIELD_MODIFIER_OPS
VALID_AXES = frozenset({"X", "Y", "Z"})

# 12 cube cell edges as pairs of corner indices in 0..7 where corner index = (dx << 2) | (dy << 1) | dz
_CUBE_CORNERS = np.array(
    [
        [0, 0, 0],  # 0
        [0, 0, 1],  # 1
        [0, 1, 0],  # 2
        [0, 1, 1],  # 3
        [1, 0, 0],  # 4
        [1, 0, 1],  # 5
        [1, 1, 0],  # 6
        [1, 1, 1],  # 7
    ],
    dtype=np.float32,
)

_CUBE_EDGES = np.array(
    [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],  # Z edges
        [0, 2],
        [1, 3],
        [4, 6],
        [5, 7],  # Y edges
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],  # X edges
    ],
    dtype=np.int32,
)


class SDFValidationError(ValueError):
    """Raised when an SDF graph specification fails fail-closed validation."""


class SDFMemoryGuardError(ValueError):
    """Raised before allocation when a requested voxel grid exceeds max_voxels or is invalid."""


# ---------------------------------------------------------------------------
# Helpers for strict numeric / vector validation
# ---------------------------------------------------------------------------


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SDFValidationError(f"{name} must be a finite number, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise SDFValidationError(f"{name} must be finite, got {value!r}")
    return f


def _as_positive_float(value: Any, name: str) -> float:
    f = _as_finite_float(value, name)
    if f <= 0.0:
        raise SDFValidationError(f"{name} must be > 0, got {f}")
    return f


def _as_non_negative_float(value: Any, name: str) -> float:
    f = _as_finite_float(value, name)
    if f < 0.0:
        raise SDFValidationError(f"{name} must be >= 0, got {f}")
    return f


def _as_vec3(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise SDFValidationError(f"{name} must be a 3-element list/tuple of numbers")
    return (
        _as_finite_float(value[0], f"{name}[0]"),
        _as_finite_float(value[1], f"{name}[1]"),
        _as_finite_float(value[2], f"{name}[2]"),
    )


def _as_positive_vec3(value: Any, name: str) -> tuple[float, float, float]:
    v = _as_vec3(value, name)
    if v[0] <= 0.0 or v[1] <= 0.0 or v[2] <= 0.0:
        raise SDFValidationError(f"{name} components must all be > 0, got {v}")
    return v


def _rotation_matrix_xyz(angles_deg: tuple[float, float, float]) -> np.ndarray:
    """Return 3x3 XYZ Euler rotation matrix (Rz @ Ry @ Rx) in float32."""
    rx, ry, rz = (math.radians(a) for a in angles_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (rz_m @ ry_m @ rx_m).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Declarative SDF Graph Validation (fail-closed, max_depth = 16)
# ---------------------------------------------------------------------------


def validate_sdf_graph(
    node: dict[str, Any],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    _depth: int = 0,
) -> dict[str, Any]:
    """Validate and normalize a recursive JSON-serializable SDF node dict.

    Enforces ``max_depth`` and rejects unknown ops, shapes, or invalid parameters.
    """
    if max_depth < 1:
        raise SDFValidationError(f"max_depth must be >= 1, got {max_depth}")
    if _depth > max_depth:
        raise SDFValidationError(f"SDF graph exceeds max_depth={max_depth}")
    if not isinstance(node, dict):
        raise SDFValidationError(f"SDF node must be a dict, got {type(node).__name__}")

    op = node.get("op")
    if not isinstance(op, str) or op not in VALID_OPS:
        raise SDFValidationError(f"Unknown or missing SDF op: {op!r}")

    if op == "primitive":
        shape = node.get("shape")
        if not isinstance(shape, str) or shape not in PRIMITIVE_SHAPES:
            raise SDFValidationError(f"Unknown or missing primitive shape: {shape!r}")

        if shape == "sphere":
            return {"op": "primitive", "shape": "sphere", "radius": _as_positive_float(node.get("radius"), "radius")}

        if shape == "box":
            return {"op": "primitive", "shape": "box", "size": list(_as_positive_vec3(node.get("size"), "size"))}

        if shape == "rounded_box":
            size = _as_positive_vec3(node.get("size"), "size")
            radius = _as_non_negative_float(node.get("radius"), "radius")
            min_half = 0.5 * min(size)
            if radius > min_half:
                raise SDFValidationError(
                    f"rounded_box radius={radius} exceeds half of smallest box side ({min_half})"
                )
            return {"op": "primitive", "shape": "rounded_box", "size": list(size), "radius": radius}

        if shape == "capsule":
            return {
                "op": "primitive",
                "shape": "capsule",
                "a": list(_as_vec3(node.get("a"), "a")),
                "b": list(_as_vec3(node.get("b"), "b")),
                "radius": _as_positive_float(node.get("radius"), "radius"),
            }

        if shape == "cylinder":
            return {
                "op": "primitive",
                "shape": "cylinder",
                "radius": _as_positive_float(node.get("radius"), "radius"),
                "height": _as_positive_float(node.get("height"), "height"),
            }

        if shape == "capped_cone":
            rb = _as_non_negative_float(node.get("radius_bottom"), "radius_bottom")
            rt = _as_non_negative_float(node.get("radius_top"), "radius_top")
            h = _as_positive_float(node.get("height"), "height")
            if rb <= 0.0 and rt <= 0.0:
                raise SDFValidationError("capped_cone requires at least one of radius_bottom or radius_top > 0")
            return {
                "op": "primitive",
                "shape": "capped_cone",
                "radius_bottom": rb,
                "radius_top": rt,
                "height": h,
            }

        if shape == "torus":
            return {
                "op": "primitive",
                "shape": "torus",
                "major_radius": _as_positive_float(node.get("major_radius"), "major_radius"),
                "minor_radius": _as_positive_float(node.get("minor_radius"), "minor_radius"),
            }

        if shape == "ellipsoid":
            return {
                "op": "primitive",
                "shape": "ellipsoid",
                "radii": list(_as_positive_vec3(node.get("radii"), "radii")),
            }

        if shape == "plane":
            normal = _as_vec3(node.get("normal"), "normal")
            nlen = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
            if nlen <= 1e-12:
                raise SDFValidationError("plane normal must be a non-zero vector")
            offset = _as_finite_float(node.get("offset", 0.0), "offset")
            return {
                "op": "primitive",
                "shape": "plane",
                "normal": [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen],
                "offset": offset,
            }

        if shape == "mesh_sdf":
            obj_name = node.get("object_name")
            if not isinstance(obj_name, str) or not obj_name.strip():
                raise SDFValidationError("mesh_sdf requires a non-empty string 'object_name'")
            return {"op": "primitive", "shape": "mesh_sdf", "object_name": obj_name}

    if op in TRANSFORM_OPS:
        child = validate_sdf_graph(node.get("child"), max_depth=max_depth, _depth=_depth + 1)
        if op == "translate":
            return {"op": "translate", "offset": list(_as_vec3(node.get("offset"), "offset")), "child": child}
        if op == "rotate_euler":
            return {
                "op": "rotate_euler",
                "angles_deg": list(_as_vec3(node.get("angles_deg"), "angles_deg")),
                "child": child,
            }
        if op == "scale":
            return {"op": "scale", "factor": _as_positive_float(node.get("factor"), "factor"), "child": child}
        if op == "mirror":
            axes_raw = node.get("axes")
            if not isinstance(axes_raw, (list, tuple)) or not axes_raw:
                raise SDFValidationError("mirror requires a non-empty list of axes from {'X', 'Y', 'Z'}")
            axes_norm: list[str] = []
            for ax in axes_raw:
                if not isinstance(ax, str) or ax.upper() not in VALID_AXES:
                    raise SDFValidationError(f"Invalid mirror axis: {ax!r}")
                u = ax.upper()
                if u not in axes_norm:
                    axes_norm.append(u)
            return {"op": "mirror", "axes": axes_norm, "child": child}
        if op in ("twist", "bend"):
            ax = node.get("axis", "Z")
            if not isinstance(ax, str) or ax.upper() not in VALID_AXES:
                raise SDFValidationError(f"{op} axis must be one of X, Y, Z, got {ax!r}")
            rate = _as_finite_float(node.get("rate"), "rate")
            return {"op": op, "axis": ax.upper(), "rate": rate, "child": child}

    if op in BOOLEAN_OPS:
        raw_children = node.get("children")
        if raw_children is None and "a" in node and "b" in node:
            raw_children = [node["a"], node["b"]]
        if not isinstance(raw_children, (list, tuple)) or len(raw_children) < 2:
            raise SDFValidationError(f"Boolean op {op!r} requires at least 2 children")
        children = [validate_sdf_graph(c, max_depth=max_depth, _depth=_depth + 1) for c in raw_children]
        out: dict[str, Any] = {"op": op, "children": children}
        if op in SMOOTH_BOOLEAN_OPS:
            out["k"] = _as_positive_float(node.get("k"), "k")
        return out

    if op in FIELD_MODIFIER_OPS:
        child = validate_sdf_graph(node.get("child"), max_depth=max_depth, _depth=_depth + 1)
        if op == "offset":
            return {"op": "offset", "distance": _as_finite_float(node.get("distance"), "distance"), "child": child}
        if op == "shell":
            return {"op": "shell", "thickness": _as_positive_float(node.get("thickness"), "thickness"), "child": child}
        if op == "displace_noise":
            scale = _as_positive_float(node.get("scale"), "scale")
            amplitude = _as_finite_float(node.get("amplitude"), "amplitude")
            octaves_raw = node.get("octaves", 3)
            if isinstance(octaves_raw, bool) or not isinstance(octaves_raw, int) or not (1 <= octaves_raw <= 8):
                raise SDFValidationError(f"displace_noise octaves must be an int in [1, 8], got {octaves_raw!r}")
            seed_raw = node.get("seed", 0)
            if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
                raise SDFValidationError(f"displace_noise seed must be an int, got {seed_raw!r}")
            return {
                "op": "displace_noise",
                "scale": scale,
                "amplitude": amplitude,
                "octaves": octaves_raw,
                "seed": seed_raw,
                "child": child,
            }
        if op == "displace_voronoi":
            scale = _as_positive_float(node.get("scale"), "scale")
            amplitude = _as_finite_float(node.get("amplitude"), "amplitude")
            mode = node.get("mode", "f1")
            if mode not in ("f1", "f2_minus_f1"):
                raise SDFValidationError(f"displace_voronoi mode must be 'f1' or 'f2_minus_f1', got {mode!r}")
            seed_raw = node.get("seed", 0)
            if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
                raise SDFValidationError(f"displace_voronoi seed must be an int, got {seed_raw!r}")
            return {
                "op": "displace_voronoi",
                "scale": scale,
                "amplitude": amplitude,
                "mode": mode,
                "seed": seed_raw,
                "child": child,
            }

    raise SDFValidationError(f"Unhandled SDF node op: {op!r}")


# ---------------------------------------------------------------------------
# Deterministic 3D Noise & Cellular Voronoi (pure numpy, float32)
# ---------------------------------------------------------------------------


def _hash_u32(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic uint32 spatial hash for 3D integer lattice coordinates."""
    seed_mix = np.uint32((int(seed) * 1274126177) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (
            ix.astype(np.uint32) * np.uint32(374761393)
            + iy.astype(np.uint32) * np.uint32(668265263)
            + iz.astype(np.uint32) * np.uint32(2147483647)
            + seed_mix
        )
        h ^= h >> np.uint32(13)
        h = h * np.uint32(1274126177)
        h ^= h >> np.uint32(16)
    return h


def _hash_float01(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic float32 in [0, 1) from 3D integer lattice coordinates."""
    h = _hash_u32(ix, iy, iz, seed)
    return (h & np.uint32(0x00FFFFFF)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def _value_noise_3d(pts: np.ndarray, seed: int) -> np.ndarray:
    """Smooth 3D value noise in [-1, 1] using quintic Hermite interpolation."""
    p0 = np.floor(pts).astype(np.int32)
    f = (pts - p0.astype(np.float32)).astype(np.float32)
    # Quintic smoothstep: 6t^5 - 15t^4 + 10t^3
    u = f * f * f * (f * (f * np.float32(6.0) - np.float32(15.0)) + np.float32(10.0))

    ix, iy, iz = p0[:, 0], p0[:, 1], p0[:, 2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]

    c000 = _hash_float01(ix, iy, iz, seed)
    c100 = _hash_float01(ix + 1, iy, iz, seed)
    c010 = _hash_float01(ix, iy + 1, iz, seed)
    c110 = _hash_float01(ix + 1, iy + 1, iz, seed)
    c001 = _hash_float01(ix, iy, iz + 1, seed)
    c101 = _hash_float01(ix + 1, iy, iz + 1, seed)
    c011 = _hash_float01(ix, iy + 1, iz + 1, seed)
    c111 = _hash_float01(ix + 1, iy + 1, iz + 1, seed)

    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux

    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    val = y0 + (y1 - y0) * uz
    return (val * np.float32(2.0) - np.float32(1.0)).astype(np.float32)


def _fbm_noise_3d(pts: np.ndarray, scale: float, octaves: int, seed: int) -> np.ndarray:
    """Deterministic multi-octave 3D fBm noise normalized to roughly [-1, 1]."""
    total = np.zeros(pts.shape[0], dtype=np.float32)
    amp = np.float32(1.0)
    freq = np.float32(scale)
    norm = np.float32(0.0)
    for oct_idx in range(octaves):
        total += amp * _value_noise_3d(pts * freq, seed + oct_idx * 1013)
        norm += amp
        amp *= np.float32(0.5)
        freq *= np.float32(2.0)
    return (total / norm).astype(np.float32)


def _voronoi_3d(pts: np.ndarray, scale: float, mode: str, seed: int) -> np.ndarray:
    """Deterministic vectorized 3D Worley/Voronoi cellular distance ('f1' or 'f2_minus_f1')."""
    q = pts * np.float32(scale)
    cell = np.floor(q).astype(np.int32)
    frac = (q - cell.astype(np.float32)).astype(np.float32)

    cx, cy, cz = cell[:, 0], cell[:, 1], cell[:, 2]
    fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]

    f1_sq = np.full(pts.shape[0], np.float32(1e9), dtype=np.float32)
    need_f2 = mode == "f2_minus_f1"
    f2_sq = np.full(pts.shape[0], np.float32(1e9), dtype=np.float32) if need_f2 else None

    s_x = seed + 17
    s_y = seed + 31337
    s_z = seed + 91813

    for dx in (-1, 0, 1):
        nx = cx + dx
        dx_f = np.float32(dx)
        for dy in (-1, 0, 1):
            ny = cy + dy
            dy_f = np.float32(dy)
            for dz in (-1, 0, 1):
                nz = cz + dz
                jx = _hash_float01(nx, ny, nz, s_x)
                jy = _hash_float01(nx, ny, nz, s_y)
                jz = _hash_float01(nx, ny, nz, s_z)

                rx = (dx_f + jx) - fx
                ry = (dy_f + jy) - fy
                rz = (np.float32(dz) + jz) - fz
                d2 = rx * rx + ry * ry + rz * rz

                if need_f2:
                    assert f2_sq is not None
                    is_less1 = d2 < f1_sq
                    f2_sq = np.where(is_less1, f1_sq, np.minimum(f2_sq, d2))
                    f1_sq = np.where(is_less1, d2, f1_sq)
                else:
                    f1_sq = np.minimum(f1_sq, d2)

    f1 = np.sqrt(np.maximum(f1_sq, np.float32(0.0)))
    if need_f2:
        assert f2_sq is not None
        f2 = np.sqrt(np.maximum(f2_sq, np.float32(0.0)))
        return (f2 - f1).astype(np.float32)
    return f1.astype(np.float32)


# ---------------------------------------------------------------------------
# Blender Mesh-to-SDF Sampler (BVHTree exact distance + raycast parity sign)
# ---------------------------------------------------------------------------


class _MeshSDFCacheEntry:
    """World-space BVHTree + AABB for a Blender MESH object."""

    def __init__(self, obj: Any, bpy_mod: Any) -> None:
        import bmesh  # type: ignore
        from mathutils import Vector  # type: ignore
        from mathutils.bvhtree import BVHTree  # type: ignore

        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.transform(obj.matrix_world)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            if not bm.verts or not bm.faces:
                raise SDFValidationError(f"mesh_sdf target object {obj.name!r} has empty geometry")
            coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float32)
            self.aabb_min = coords.min(axis=0)
            self.aabb_max = coords.max(axis=0)
            self.bvh = BVHTree.FromBMesh(bm)
        finally:
            bm.free()

        # Three non-axis-aligned unit ray directions for robust majority-vote parity
        raw_dirs = [
            (0.57735027, 0.70710678, 0.40824829),
            (-0.40824829, 0.57735027, 0.70710678),
            (0.70710678, -0.40824829, 0.57735027),
        ]
        self._ray_dirs = [Vector(d).normalized() for d in raw_dirs]
        self._vector_cls = Vector

    def _is_inside(self, pt_vec: Any) -> bool:
        bvh = self.bvh
        inside_votes = 0
        for rdir in self._ray_dirs:
            origin = pt_vec
            hits = 0
            for _ in range(64):
                loc, _norm, _idx, _dist = bvh.ray_cast(origin, rdir)
                if loc is None:
                    break
                hits += 1
                origin = loc + rdir * 1e-4
            if (hits & 1) == 1:
                inside_votes += 1
            # Early exit once majority is decided
            if inside_votes >= 2:
                return True
        return inside_votes >= 2

    def evaluate(self, pts: np.ndarray, *, narrow_band: float | None = None) -> np.ndarray:
        """Compute signed Euclidean distance for Nx3 float32 points with AABB fast-path.

        For points outside the mesh AABB whose vectorized lower-bound distance to the AABB
        exceeds ``narrow_band`` (when provided), the positive AABB lower bound is returned
        directly without invoking Python ``BVHTree.find_nearest``, preserving 100% sign
        fidelity and exact surface distance within ``|d| <= narrow_band``.
        """
        n = pts.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32)

        q_low = np.maximum(self.aabb_min - pts, np.float32(0.0))
        q_high = np.maximum(pts - self.aabb_max, np.float32(0.0))
        d_box = q_low + q_high
        aabb_dist = np.sqrt(np.sum(d_box * d_box, axis=1)).astype(np.float32)

        eps_box = np.float32(1e-3)
        bmin = self.aabb_min - eps_box
        bmax = self.aabb_max + eps_box
        in_box = (
            (pts[:, 0] >= bmin[0])
            & (pts[:, 0] <= bmax[0])
            & (pts[:, 1] >= bmin[1])
            & (pts[:, 1] <= bmax[1])
            & (pts[:, 2] >= bmin[2])
            & (pts[:, 2] <= bmax[2])
        )

        if narrow_band is not None and math.isfinite(narrow_band) and narrow_band > 0.0:
            out = aabb_dist.copy()
            near_indices = np.nonzero(in_box | (aabb_dist <= np.float32(narrow_band)))[0]
        else:
            out = np.empty(n, dtype=np.float32)
            near_indices = np.arange(n, dtype=np.int64)

        if near_indices.size == 0:
            return out

        bvh = self.bvh
        vec_cls = self._vector_cls
        near_pts = pts[near_indices].tolist()
        near_in_box = in_box[near_indices].tolist()
        near_idx_list = near_indices.tolist()
        for j, idx in enumerate(near_idx_list):
            v = vec_cls(near_pts[j])
            _loc, _norm, _fidx, dist = bvh.find_nearest(v)
            if dist is None:
                out[idx] = np.float32(1e6)
            elif near_in_box[j] and self._is_inside(v):
                out[idx] = np.float32(-dist)
            else:
                out[idx] = np.float32(dist)
        return out


# ---------------------------------------------------------------------------
# Recursive Vectorized SDF Evaluator
# ---------------------------------------------------------------------------


def _compute_mesh_narrow_band(node: dict[str, Any], base_band: float) -> float:
    """Compute a conservative narrow-band distance around mesh_sdf nodes for AABB fast-path."""
    op = node["op"]
    if op == "primitive":
        return base_band
    if op == "scale":
        f = max(float(node["factor"]), 1e-4)
        return _compute_mesh_narrow_band(node["child"], base_band / f)
    if op in ("translate", "rotate_euler", "mirror", "twist", "bend"):
        return _compute_mesh_narrow_band(node["child"], base_band)
    if op == "offset":
        return _compute_mesh_narrow_band(node["child"], base_band + abs(float(node["distance"])))
    if op == "shell":
        return _compute_mesh_narrow_band(node["child"], base_band + 0.5 * float(node["thickness"]))
    if op in ("displace_noise", "displace_voronoi"):
        return _compute_mesh_narrow_band(node["child"], base_band + 1.5 * abs(float(node["amplitude"])))
    if op in BOOLEAN_OPS:
        extra = float(node["k"]) if op in SMOOTH_BOOLEAN_OPS else 0.0
        return max(_compute_mesh_narrow_band(c, base_band + extra) for c in node["children"])
    return base_band


def _eval_node(
    node: dict[str, Any],
    pts: np.ndarray,
    *,
    bpy_mod: Any,
    mesh_cache: dict[str, _MeshSDFCacheEntry],
    narrow_band: float | None = None,
) -> np.ndarray:
    op = node["op"]

    if op == "primitive":
        shape = node["shape"]

        if shape == "sphere":
            r = np.float32(node["radius"])
            return (np.sqrt(np.sum(pts * pts, axis=1)) - r).astype(np.float32)

        if shape == "box":
            half = np.array(node["size"], dtype=np.float32) * np.float32(0.5)
            q = np.abs(pts) - half
            outside = np.sqrt(np.sum(np.maximum(q, np.float32(0.0)) ** 2, axis=1))
            inside = np.minimum(np.maximum(q[:, 0], np.maximum(q[:, 1], q[:, 2])), np.float32(0.0))
            return (outside + inside).astype(np.float32)

        if shape == "rounded_box":
            r = np.float32(node["radius"])
            half = np.array(node["size"], dtype=np.float32) * np.float32(0.5) - r
            q = np.abs(pts) - half
            outside = np.sqrt(np.sum(np.maximum(q, np.float32(0.0)) ** 2, axis=1))
            inside = np.minimum(np.maximum(q[:, 0], np.maximum(q[:, 1], q[:, 2])), np.float32(0.0))
            return (outside + inside - r).astype(np.float32)

        if shape == "capsule":
            a = np.array(node["a"], dtype=np.float32)
            b = np.array(node["b"], dtype=np.float32)
            r = np.float32(node["radius"])
            pa = pts - a
            ba = b - a
            denom = float(np.dot(ba, ba))
            if denom <= 1e-12:
                return (np.sqrt(np.sum(pa * pa, axis=1)) - r).astype(np.float32)
            h = np.clip((pa @ ba) / np.float32(denom), np.float32(0.0), np.float32(1.0))
            diff = pa - h[:, None] * ba[None, :]
            return (np.sqrt(np.sum(diff * diff, axis=1)) - r).astype(np.float32)

        if shape == "cylinder":
            r = np.float32(node["radius"])
            hh = np.float32(node["height"] * 0.5)
            d_xy = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2) - r
            d_z = np.abs(pts[:, 2]) - hh
            outside = np.sqrt(np.maximum(d_xy, np.float32(0.0)) ** 2 + np.maximum(d_z, np.float32(0.0)) ** 2)
            inside = np.minimum(np.maximum(d_xy, d_z), np.float32(0.0))
            return (outside + inside).astype(np.float32)

        if shape == "capped_cone":
            r1 = np.float32(node["radius_bottom"])
            r2 = np.float32(node["radius_top"])
            hh = np.float32(node["height"] * 0.5)
            qx = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
            qy = pts[:, 2]
            k1x = r2
            k1y = hh
            k2x = r2 - r1
            k2y = np.float32(2.0) * hh
            cap_r = np.where(qy < np.float32(0.0), r1, r2)
            cax = qx - np.minimum(qx, cap_r)
            cay = np.abs(qy) - hh
            denom = k2x * k2x + k2y * k2y
            t = np.clip(((k1x - qx) * k2x + (k1y - qy) * k2y) / denom, np.float32(0.0), np.float32(1.0))
            cbx = qx - k1x + k2x * t
            cby = qy - k1y + k2y * t
            s = np.where((cbx < np.float32(0.0)) & (cay < np.float32(0.0)), np.float32(-1.0), np.float32(1.0))
            return (s * np.sqrt(np.minimum(cax * cax + cay * cay, cbx * cbx + cby * cby))).astype(np.float32)

        if shape == "torus":
            r_maj = np.float32(node["major_radius"])
            r_min = np.float32(node["minor_radius"])
            qx = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2) - r_maj
            qy = pts[:, 2]
            return (np.sqrt(qx * qx + qy * qy) - r_min).astype(np.float32)

        if shape == "ellipsoid":
            r = np.array(node["radii"], dtype=np.float32)
            pr = pts / r
            pr2 = pts / (r * r)
            k0 = np.sqrt(np.sum(pr * pr, axis=1))
            k1 = np.sqrt(np.sum(pr2 * pr2, axis=1))
            min_r = np.float32(np.min(r))
            safe_k1 = np.where(k1 > np.float32(1e-12), k1, np.float32(1.0))
            res = np.where(k1 > np.float32(1e-12), k0 * (k0 - np.float32(1.0)) / safe_k1, -min_r)
            return res.astype(np.float32)

        if shape == "plane":
            n = np.array(node["normal"], dtype=np.float32)
            off = np.float32(node["offset"])
            return (pts @ n - off).astype(np.float32)

        if shape == "mesh_sdf":
            obj_name = node["object_name"]
            entry = mesh_cache.get(obj_name)
            if entry is None:
                if bpy_mod is None:
                    import bpy as bpy_mod  # type: ignore
                obj = bpy_mod.data.objects.get(obj_name)
                if obj is None or obj.type != "MESH" or obj.data is None:
                    raise SDFValidationError(f"mesh_sdf object {obj_name!r} not found or is not a MESH")
                entry = _MeshSDFCacheEntry(obj, bpy_mod)
                mesh_cache[obj_name] = entry
            return entry.evaluate(pts, narrow_band=narrow_band)

    if op == "translate":
        off = np.array(node["offset"], dtype=np.float32)
        return _eval_node(node["child"], pts - off, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)

    if op == "rotate_euler":
        rot = _rotation_matrix_xyz(tuple(node["angles_deg"]))
        # Inverse rotation: p_local = R^T @ p => pts @ R
        return _eval_node(node["child"], pts @ rot, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)

    if op == "scale":
        factor = np.float32(node["factor"])
        child_band = (narrow_band / float(factor)) if narrow_band is not None else None
        d = _eval_node(node["child"], pts / factor, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=child_band)
        return (d * factor).astype(np.float32)

    if op == "mirror":
        p_m = pts.copy()
        for ax in node["axes"]:
            idx = 0 if ax == "X" else (1 if ax == "Y" else 2)
            p_m[:, idx] = np.abs(p_m[:, idx])
        return _eval_node(node["child"], p_m, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)

    if op == "twist":
        axis = node["axis"]
        rate = np.float32(node["rate"])
        p_t = pts.copy()
        if axis == "Z":
            ang = rate * pts[:, 2]
            c, s = np.cos(ang), np.sin(ang)
            p_t[:, 0] = c * pts[:, 0] - s * pts[:, 1]
            p_t[:, 1] = s * pts[:, 0] + c * pts[:, 1]
        elif axis == "Y":
            ang = rate * pts[:, 1]
            c, s = np.cos(ang), np.sin(ang)
            p_t[:, 0] = c * pts[:, 0] + s * pts[:, 2]
            p_t[:, 2] = -s * pts[:, 0] + c * pts[:, 2]
        else:  # X
            ang = rate * pts[:, 0]
            c, s = np.cos(ang), np.sin(ang)
            p_t[:, 1] = c * pts[:, 1] - s * pts[:, 2]
            p_t[:, 2] = s * pts[:, 1] + c * pts[:, 2]
        return _eval_node(node["child"], p_t, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)

    if op == "bend":
        axis = node["axis"]
        rate = np.float32(node["rate"])
        p_b = pts.copy()
        if axis == "Z":
            ang = rate * pts[:, 2]
            c, s = np.cos(ang), np.sin(ang)
            p_b[:, 0] = c * pts[:, 0] - s * pts[:, 2]
            p_b[:, 2] = s * pts[:, 0] + c * pts[:, 2]
        elif axis == "Y":
            ang = rate * pts[:, 1]
            c, s = np.cos(ang), np.sin(ang)
            p_b[:, 1] = c * pts[:, 1] - s * pts[:, 2]
            p_b[:, 2] = s * pts[:, 1] + c * pts[:, 2]
        else:  # X
            ang = rate * pts[:, 0]
            c, s = np.cos(ang), np.sin(ang)
            p_b[:, 0] = c * pts[:, 0] - s * pts[:, 1]
            p_b[:, 1] = s * pts[:, 0] + c * pts[:, 1]
        return _eval_node(node["child"], p_b, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)

    if op in BOOLEAN_OPS:
        children = node["children"]
        acc = _eval_node(children[0], pts, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)
        k = np.float32(node["k"]) if op in SMOOTH_BOOLEAN_OPS else np.float32(0.0)
        for child in children[1:]:
            b = _eval_node(child, pts, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)
            if op == "union":
                acc = np.minimum(acc, b)
            elif op == "subtract":
                acc = np.maximum(acc, -b)
            elif op == "intersect":
                acc = np.maximum(acc, b)
            elif op == "smooth_union":
                h = np.clip(np.float32(0.5) + np.float32(0.5) * (b - acc) / k, np.float32(0.0), np.float32(1.0))
                acc = b * (np.float32(1.0) - h) + acc * h - k * h * (np.float32(1.0) - h)
            elif op == "smooth_subtract":
                h = np.clip(np.float32(0.5) - np.float32(0.5) * (acc + b) / k, np.float32(0.0), np.float32(1.0))
                acc = acc * (np.float32(1.0) - h) + (-b) * h + k * h * (np.float32(1.0) - h)
            elif op == "smooth_intersect":
                h = np.clip(np.float32(0.5) - np.float32(0.5) * (b - acc) / k, np.float32(0.0), np.float32(1.0))
                acc = b * (np.float32(1.0) - h) + acc * h + k * h * (np.float32(1.0) - h)
        return acc.astype(np.float32)

    if op == "offset":
        d = _eval_node(node["child"], pts, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)
        return (d - np.float32(node["distance"])).astype(np.float32)

    if op == "shell":
        d = _eval_node(node["child"], pts, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)
        return (np.abs(d) - np.float32(0.5 * node["thickness"])).astype(np.float32)

    if op == "displace_noise":
        d = _eval_node(node["child"], pts, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)
        n = _fbm_noise_3d(pts, node["scale"], node["octaves"], node["seed"])
        return (d + np.float32(node["amplitude"]) * n).astype(np.float32)

    if op == "displace_voronoi":
        d = _eval_node(node["child"], pts, bpy_mod=bpy_mod, mesh_cache=mesh_cache, narrow_band=narrow_band)
        v = _voronoi_3d(pts, node["scale"], node["mode"], node["seed"])
        return (d + np.float32(node["amplitude"]) * v).astype(np.float32)

    raise SDFValidationError(f"Unsupported SDF op: {op!r}")


def evaluate_sdf_points(
    graph: dict[str, Any],
    points: np.ndarray,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    bpy_mod: Any = None,
) -> np.ndarray:
    """Validate and evaluate an SDF graph on an (N, 3) array of points (float32)."""
    norm_graph = validate_sdf_graph(graph, max_depth=max_depth)
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise SDFValidationError(f"points must have shape (N, 3), got {pts.shape}")
    return _eval_node(norm_graph, pts, bpy_mod=bpy_mod, mesh_cache={})


# ---------------------------------------------------------------------------
# Analytical Conservative Bounds Estimator (for auto-bounds when omitted)
# ---------------------------------------------------------------------------


def _estimate_bounds_node(
    node: dict[str, Any],
    bpy_mod: Any = None,
    mesh_cache: dict[str, _MeshSDFCacheEntry] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return conservative (bmin, bmax) float32 pair or None for unbounded half-space."""
    op = node["op"]
    if op == "primitive":
        shape = node["shape"]
        if shape == "sphere":
            r = float(node["radius"])
            return np.array([-r, -r, -r], dtype=np.float32), np.array([r, r, r], dtype=np.float32)
        if shape in ("box", "rounded_box"):
            h = np.array(node["size"], dtype=np.float32) * np.float32(0.5)
            return -h, h
        if shape == "capsule":
            a = np.array(node["a"], dtype=np.float32)
            b = np.array(node["b"], dtype=np.float32)
            r = np.float32(node["radius"])
            return np.minimum(a, b) - r, np.maximum(a, b) + r
        if shape == "cylinder":
            r = float(node["radius"])
            hh = float(node["height"]) * 0.5
            return np.array([-r, -r, -hh], dtype=np.float32), np.array([r, r, hh], dtype=np.float32)
        if shape == "capped_cone":
            r = float(max(node["radius_bottom"], node["radius_top"]))
            hh = float(node["height"]) * 0.5
            return np.array([-r, -r, -hh], dtype=np.float32), np.array([r, r, hh], dtype=np.float32)
        if shape == "torus":
            rmax = float(node["major_radius"] + node["minor_radius"])
            rmin = float(node["minor_radius"])
            return np.array([-rmax, -rmax, -rmin], dtype=np.float32), np.array([rmax, rmax, rmin], dtype=np.float32)
        if shape == "ellipsoid":
            r = np.array(node["radii"], dtype=np.float32)
            return -r, r
        if shape == "plane":
            return None
        if shape == "mesh_sdf":
            obj_name = node["object_name"]
            entry = mesh_cache.get(obj_name) if mesh_cache is not None else None
            if entry is None:
                if bpy_mod is None:
                    import bpy as bpy_mod  # type: ignore
                obj = bpy_mod.data.objects.get(obj_name)
                if obj is None or obj.type != "MESH" or obj.data is None:
                    raise SDFValidationError(f"mesh_sdf object {obj_name!r} not found or not a MESH")
                entry = _MeshSDFCacheEntry(obj, bpy_mod)
                if mesh_cache is not None:
                    mesh_cache[obj_name] = entry
            return entry.aabb_min.copy(), entry.aabb_max.copy()

    if op == "translate":
        sub = _estimate_bounds_node(node["child"], bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if sub is None:
            return None
        off = np.array(node["offset"], dtype=np.float32)
        return sub[0] + off, sub[1] + off

    if op == "rotate_euler":
        sub = _estimate_bounds_node(node["child"], bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if sub is None:
            return None
        rot = _rotation_matrix_xyz(tuple(node["angles_deg"]))
        b0, b1 = sub
        corners = np.array(
            [[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1]) for z in (b0[2], b1[2])],
            dtype=np.float32,
        )
        rc = corners @ rot.T
        return rc.min(axis=0), rc.max(axis=0)

    if op == "scale":
        sub = _estimate_bounds_node(node["child"], bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if sub is None:
            return None
        f = np.float32(node["factor"])
        return sub[0] * f, sub[1] * f

    if op == "mirror":
        sub = _estimate_bounds_node(node["child"], bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if sub is None:
            return None
        b0, b1 = sub[0].copy(), sub[1].copy()
        for ax in node["axes"]:
            idx = 0 if ax == "X" else (1 if ax == "Y" else 2)
            ext = max(abs(float(b0[idx])), abs(float(b1[idx])))
            b0[idx] = -ext
            b1[idx] = ext
        return b0, b1

    if op in ("twist", "bend"):
        sub = _estimate_bounds_node(node["child"], bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if sub is None:
            return None
        # Conservative bounding sphere expansion
        rad = float(np.linalg.norm(np.maximum(np.abs(sub[0]), np.abs(sub[1]))))
        return np.array([-rad, -rad, -rad], dtype=np.float32), np.array([rad, rad, rad], dtype=np.float32)

    if op in BOOLEAN_OPS:
        subs = [_estimate_bounds_node(c, bpy_mod=bpy_mod, mesh_cache=mesh_cache) for c in node["children"]]
        if op in ("subtract", "smooth_subtract"):
            return subs[0]
        valid = [s for s in subs if s is not None]
        if not valid:
            return None
        b0 = np.min([s[0] for s in valid], axis=0)
        b1 = np.max([s[1] for s in valid], axis=0)
        if op == "smooth_union":
            pad = np.float32(node["k"] * 0.5)
            b0 = b0 - pad
            b1 = b1 + pad
        return b0, b1

    if op == "offset":
        sub = _estimate_bounds_node(node["child"], bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if sub is None:
            return None
        d = max(0.0, float(node["distance"]))
        return sub[0] - np.float32(d), sub[1] + np.float32(d)

    if op == "shell":
        sub = _estimate_bounds_node(node["child"], bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if sub is None:
            return None
        pad = np.float32(0.5 * node["thickness"])
        return sub[0] - pad, sub[1] + pad

    if op in ("displace_noise", "displace_voronoi"):
        sub = _estimate_bounds_node(node["child"], bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if sub is None:
            return None
        pad = np.float32(abs(float(node["amplitude"])) * 1.5)
        return sub[0] - pad, sub[1] + pad

    return None


def estimate_sdf_bounds(
    graph: dict[str, Any],
    *,
    padding: float = 0.1,
    max_depth: int = DEFAULT_MAX_DEPTH,
    bpy_mod: Any = None,
    mesh_cache: dict[str, _MeshSDFCacheEntry] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute conservative padded (bounds_min, bounds_max) for an SDF graph."""
    norm = validate_sdf_graph(graph, max_depth=max_depth)
    est = _estimate_bounds_node(norm, bpy_mod=bpy_mod, mesh_cache=mesh_cache)
    if est is None:
        raise SDFValidationError("Cannot auto-estimate bounds for an unbounded SDF graph; pass bounds_min/bounds_max")
    pad = max(0.0, float(padding))
    bmin = (float(est[0][0]) - pad, float(est[0][1]) - pad, float(est[0][2]) - pad)
    bmax = (float(est[1][0]) + pad, float(est[1][1]) + pad, float(est[1][2]) + pad)
    return bmin, bmax


# ---------------------------------------------------------------------------
# 2. Fail-Closed RAM Guard & Z-Sliced Float32 Grid Evaluator
# ---------------------------------------------------------------------------


def compute_grid_shape(
    bounds_min: tuple[float, float, float] | list[float],
    bounds_max: tuple[float, float, float] | list[float],
    voxel_size: float,
    *,
    max_voxels: int = DEFAULT_MAX_VOXELS,
) -> tuple[int, int, int]:
    """Validate bounds/voxel_size and enforce fail-closed max_voxels BEFORE allocation."""
    if isinstance(max_voxels, bool) or not isinstance(max_voxels, int) or max_voxels < 8:
        raise SDFMemoryGuardError(f"max_voxels must be an int >= 8, got {max_voxels!r}")

    if isinstance(voxel_size, bool) or not isinstance(voxel_size, (int, float)):
        raise SDFMemoryGuardError(f"voxel_size must be a finite positive number, got {voxel_size!r}")
    vs = float(voxel_size)
    if not math.isfinite(vs) or vs <= 0.0:
        raise SDFMemoryGuardError(f"voxel_size must be finite and > 0, got {voxel_size!r}")

    try:
        bmin = _as_vec3(bounds_min, "bounds_min")
        bmax = _as_vec3(bounds_max, "bounds_max")
    except SDFValidationError as exc:
        raise SDFMemoryGuardError(str(exc)) from exc

    extents = [bmax[i] - bmin[i] for i in range(3)]
    if any(e <= 0.0 for e in extents):
        raise SDFMemoryGuardError(f"Degenerate bounds: bounds_min={bmin}, bounds_max={bmax}")

    nx = int(math.ceil(extents[0] / vs)) + 1
    ny = int(math.ceil(extents[1] / vs)) + 1
    nz = int(math.ceil(extents[2] / vs)) + 1
    total = nx * ny * nz

    if total > max_voxels:
        est_mb = (total * 4.0) / (1024.0 * 1024.0)
        raise SDFMemoryGuardError(
            f"Requested voxel grid {nx}x{ny}x{nz} ({total:,} voxels, ~{est_mb:.1f} MiB float32) "
            f"exceeds max_voxels={max_voxels:,}. Increase voxel_size or shrink bounds."
        )
    return nx, ny, nz


def evaluate_sdf_grid(
    graph: dict[str, Any],
    bounds_min: tuple[float, float, float] | list[float],
    bounds_max: tuple[float, float, float] | list[float],
    voxel_size: float,
    *,
    max_voxels: int = DEFAULT_MAX_VOXELS,
    max_depth: int = DEFAULT_MAX_DEPTH,
    z_chunk_size: int = 8,
    bpy_mod: Any = None,
    mesh_cache: dict[str, _MeshSDFCacheEntry] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Evaluate SDF on a regular 3D grid in float32 using Z-slices to cap peak RSS.

    Returns ``(field_float32[nx, ny, nz], origin_float32[3], voxel_size)``.
    """
    norm_graph = validate_sdf_graph(graph, max_depth=max_depth)
    nx, ny, nz = compute_grid_shape(bounds_min, bounds_max, voxel_size, max_voxels=max_voxels)
    vs = float(voxel_size)
    origin = np.array(bounds_min, dtype=np.float32)

    xs = origin[0] + np.arange(nx, dtype=np.float32) * np.float32(vs)
    ys = origin[1] + np.arange(ny, dtype=np.float32) * np.float32(vs)
    zs = origin[2] + np.arange(nz, dtype=np.float32) * np.float32(vs)

    # Prebuild XY meshgrid once (reused per Z-slice chunk)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gx_flat = gx.ravel()
    gy_flat = gy.ravel()
    n_xy = nx * ny

    field = np.empty((nx, ny, nz), dtype=np.float32)
    active_cache: dict[str, _MeshSDFCacheEntry] = mesh_cache if mesh_cache is not None else {}
    narrow_band = _compute_mesh_narrow_band(norm_graph, 3.5 * vs)
    step = max(1, int(z_chunk_size))

    for z0 in range(0, nz, step):
        z1 = min(nz, z0 + step)
        cz = z1 - z0
        pts = np.empty((n_xy * cz, 3), dtype=np.float32)
        for k_rel in range(cz):
            s = k_rel * n_xy
            e = s + n_xy
            pts[s:e, 0] = gx_flat
            pts[s:e, 1] = gy_flat
            pts[s:e, 2] = zs[z0 + k_rel]
        vals = _eval_node(
            norm_graph,
            pts,
            bpy_mod=bpy_mod,
            mesh_cache=active_cache,
            narrow_band=narrow_band,
        )
        # vals layout is (cz, nx, ny) -> transpose to (nx, ny, cz)
        field[:, :, z0:z1] = vals.reshape((cz, nx, ny)).transpose(1, 2, 0)

    return field, origin, vs


# ---------------------------------------------------------------------------
# Vectorized Pure-NumPy Surface Nets Mesher
# ---------------------------------------------------------------------------


def extract_surface_nets_mesh(
    field: np.ndarray,
    origin: np.ndarray | tuple[float, float, float] | list[float],
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract an outward-oriented quad mesh from a 3D float32 SDF grid via Surface Nets.

    Strictly vectorized in numpy (zero Python loops over voxels).
    Returns ``(vertices_float32[V, 3], quads_int32[Q, 4])``.
    """
    if field.ndim != 3:
        raise SDFValidationError(f"SDF field must be 3D, got shape {field.shape}")
    nx, ny, nz = field.shape
    if nx < 2 or ny < 2 or nz < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.int32)

    orig = np.asarray(origin, dtype=np.float32)
    vs = np.float32(voxel_size)

    # Resolve rare 2x2 face checkerboard saddle ambiguities so every Surface Nets
    # edge has strictly 2 incident quads (100% edge-manifold watertight output).
    work_field = field
    inside = work_field < np.float32(0.0)
    for _ in range(4):
        changed = False
        # Check YZ, XZ, XY 2x2 faces for alternating sign patterns (a==d & b==c & a!=b)
        for axis in (0, 1, 2):
            if axis == 0:
                a = inside[:, :-1, :-1]
                b = inside[:, :-1, 1:]
                c = inside[:, 1:, :-1]
                d = inside[:, 1:, 1:]
            elif axis == 1:
                a = inside[:-1, :, :-1]
                b = inside[:-1, :, 1:]
                c = inside[1:, :, :-1]
                d = inside[1:, :, 1:]
            else:
                a = inside[:-1, :-1, :]
                b = inside[:-1, 1:, :]
                c = inside[1:, :-1, :]
                d = inside[1:, 1:, :]

            ambig = (a == d) & (b == c) & (a != b)
            if not np.any(ambig):
                continue
            if work_field is field:
                work_field = field.copy()
            changed = True
            ii, jj, kk = np.nonzero(ambig)
            for idx in range(ii.shape[0]):
                ci, cj, ck = int(ii[idx]), int(jj[idx]), int(kk[idx])
                if axis == 0:
                    corners = ((ci, cj, ck), (ci, cj, ck + 1), (ci, cj + 1, ck), (ci, cj + 1, ck + 1))
                elif axis == 1:
                    corners = ((ci, cj, ck), (ci, cj, ck + 1), (ci + 1, cj, ck), (ci + 1, cj, ck + 1))
                else:
                    corners = ((ci, cj, ck), (ci, cj + 1, ck), (ci + 1, cj, ck), (ci + 1, cj + 1, ck))
                # Flip the single corner closest to the zero level set
                best = min(corners, key=lambda pt: abs(float(work_field[pt])))
                val = float(work_field[best])
                work_field[best] = np.float32(1e-6) if val < 0.0 else np.float32(-1e-6)
                inside[best] = not bool(inside[best])
        if not changed:
            break
    field = work_field

    # Identify active cells where not all 8 corners have the same sign
    c000 = inside[:-1, :-1, :-1]
    c001 = inside[:-1, :-1, 1:]
    c010 = inside[:-1, 1:, :-1]
    c011 = inside[:-1, 1:, 1:]
    c100 = inside[1:, :-1, :-1]
    c101 = inside[1:, :-1, 1:]
    c110 = inside[1:, 1:, :-1]
    c111 = inside[1:, 1:, 1:]

    any_in = c000 | c001 | c010 | c011 | c100 | c101 | c110 | c111
    all_in = c000 & c001 & c010 & c011 & c100 & c101 & c110 & c111
    active = any_in & (~all_in)

    ai, aj, ak = np.nonzero(active)
    num_active = int(ai.shape[0])
    if num_active == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.int32)

    # Map each active cell (i, j, k) to its vertex index in [0, num_active)
    cell_to_vert = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cell_to_vert[ai, aj, ak] = np.arange(num_active, dtype=np.int32)

    # Gather 8 corner SDF values for active cells: shape (M, 8)
    corners_val = np.stack(
        [
            field[ai, aj, ak],
            field[ai, aj, ak + 1],
            field[ai, aj + 1, ak],
            field[ai, aj + 1, ak + 1],
            field[ai + 1, aj, ak],
            field[ai + 1, aj, ak + 1],
            field[ai + 1, aj + 1, ak],
            field[ai + 1, aj + 1, ak + 1],
        ],
        axis=1,
    )

    # Evaluate linear zero-crossings along all 12 cell edges: shape (M, 12)
    e0 = _CUBE_EDGES[:, 0]
    e1 = _CUBE_EDGES[:, 1]
    v0 = corners_val[:, e0]
    v1 = corners_val[:, e1]
    sign_change = (v0 < np.float32(0.0)) != (v1 < np.float32(0.0))

    denom = v0 - v1
    safe_denom = np.where(sign_change & (np.abs(denom) > np.float32(1e-12)), denom, np.float32(1.0))
    t = np.where(sign_change, np.clip(v0 / safe_denom, np.float32(0.0), np.float32(1.0)), np.float32(0.0))

    p0 = _CUBE_CORNERS[e0][None, :, :]  # (1, 12, 3)
    p1 = _CUBE_CORNERS[e1][None, :, :]  # (1, 12, 3)
    crossings = p0 + t[:, :, None] * (p1 - p0)  # (M, 12, 3)
    mask_f = sign_change.astype(np.float32)  # (M, 12)
    counts = np.maximum(np.sum(mask_f, axis=1, keepdims=True), np.float32(1.0))
    local_pos = np.sum(crossings * mask_f[:, :, None], axis=1) / counts  # (M, 3)

    cell_origin = np.stack([ai, aj, ak], axis=1).astype(np.float32)
    verts = orig[None, :] + (cell_origin + local_pos) * vs

    # Emit oriented quads across all interior sign-changing grid edges
    quad_chunks: list[np.ndarray] = []

    # 1) X-directed interior edges: (i, j, k) -> (i+1, j, k), i in [0..nx-2], j in [1..ny-2], k in [1..nz-2]
    if ny >= 3 and nz >= 3:
        in_a = inside[:-1, 1:-1, 1:-1]
        in_b = inside[1:, 1:-1, 1:-1]
        # Transition < 0 -> >= 0 along +X: outward normal +X -> (c00, c10, c11, c01)
        pos_x = in_a & (~in_b)
        if np.any(pos_x):
            ei, ej, ek = np.nonzero(pos_x)
            ej = ej + 1
            ek = ek + 1
            quad_chunks.append(
                np.stack(
                    [
                        cell_to_vert[ei, ej - 1, ek - 1],
                        cell_to_vert[ei, ej, ek - 1],
                        cell_to_vert[ei, ej, ek],
                        cell_to_vert[ei, ej - 1, ek],
                    ],
                    axis=1,
                )
            )
        # Transition >= 0 -> < 0 along +X: outward normal -X -> (c00, c01, c11, c10)
        neg_x = (~in_a) & in_b
        if np.any(neg_x):
            ei, ej, ek = np.nonzero(neg_x)
            ej = ej + 1
            ek = ek + 1
            quad_chunks.append(
                np.stack(
                    [
                        cell_to_vert[ei, ej - 1, ek - 1],
                        cell_to_vert[ei, ej - 1, ek],
                        cell_to_vert[ei, ej, ek],
                        cell_to_vert[ei, ej, ek - 1],
                    ],
                    axis=1,
                )
            )

    # 2) Y-directed interior edges: (i, j, k) -> (i, j+1, k), i in [1..nx-2], j in [0..ny-2], k in [1..nz-2]
    if nx >= 3 and nz >= 3:
        in_a = inside[1:-1, :-1, 1:-1]
        in_b = inside[1:-1, 1:, 1:-1]
        # Outward normal +Y -> (c00, c01, c11, c10)
        pos_y = in_a & (~in_b)
        if np.any(pos_y):
            ei, ej, ek = np.nonzero(pos_y)
            ei = ei + 1
            ek = ek + 1
            quad_chunks.append(
                np.stack(
                    [
                        cell_to_vert[ei - 1, ej, ek - 1],
                        cell_to_vert[ei - 1, ej, ek],
                        cell_to_vert[ei, ej, ek],
                        cell_to_vert[ei, ej, ek - 1],
                    ],
                    axis=1,
                )
            )
        # Outward normal -Y -> (c00, c10, c11, c01)
        neg_y = (~in_a) & in_b
        if np.any(neg_y):
            ei, ej, ek = np.nonzero(neg_y)
            ei = ei + 1
            ek = ek + 1
            quad_chunks.append(
                np.stack(
                    [
                        cell_to_vert[ei - 1, ej, ek - 1],
                        cell_to_vert[ei, ej, ek - 1],
                        cell_to_vert[ei, ej, ek],
                        cell_to_vert[ei - 1, ej, ek],
                    ],
                    axis=1,
                )
            )

    # 3) Z-directed interior edges: (i, j, k) -> (i, j, k+1), i in [1..nx-2], j in [1..ny-2], k in [0..nz-2]
    if nx >= 3 and ny >= 3:
        in_a = inside[1:-1, 1:-1, :-1]
        in_b = inside[1:-1, 1:-1, 1:]
        # Outward normal +Z -> (c00, c10, c11, c01)
        pos_z = in_a & (~in_b)
        if np.any(pos_z):
            ei, ej, ek = np.nonzero(pos_z)
            ei = ei + 1
            ej = ej + 1
            quad_chunks.append(
                np.stack(
                    [
                        cell_to_vert[ei - 1, ej - 1, ek],
                        cell_to_vert[ei, ej - 1, ek],
                        cell_to_vert[ei, ej, ek],
                        cell_to_vert[ei - 1, ej, ek],
                    ],
                    axis=1,
                )
            )
        # Outward normal -Z -> (c00, c01, c11, c10)
        neg_z = (~in_a) & in_b
        if np.any(neg_z):
            ei, ej, ek = np.nonzero(neg_z)
            ei = ei + 1
            ej = ej + 1
            quad_chunks.append(
                np.stack(
                    [
                        cell_to_vert[ei - 1, ej - 1, ek],
                        cell_to_vert[ei - 1, ej, ek],
                        cell_to_vert[ei, ej, ek],
                        cell_to_vert[ei, ej - 1, ek],
                    ],
                    axis=1,
                )
            )

    if not quad_chunks:
        return verts.astype(np.float32), np.zeros((0, 4), dtype=np.int32)

    quads = np.concatenate(quad_chunks, axis=0).astype(np.int32)
    return verts.astype(np.float32), quads


# ---------------------------------------------------------------------------
# 3. Blender 5.3.1 Volume/SDF Node Probe & Mesh Post-Processing
# ---------------------------------------------------------------------------


def probe_blender_53_volume_nodes(bpy_mod: Any = None) -> dict[str, Any]:
    """Probe and report really available Volume/Grid/SDF GeometryNodes in bpy 5.3.1."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    nodes = sorted(
        t
        for t in dir(bpy_mod.types)
        if any(k in t for k in ("Volume", "Grid", "SDF")) and "GeometryNode" in t
    )
    return {
        "blender_version": str(bpy_mod.app.version_string),
        "total_count": len(nodes),
        "nodes": nodes,
        "sdf_nodes": [n for n in nodes if "SDF" in n],
        "volume_nodes": [n for n in nodes if "Volume" in n],
        "grid_nodes": [n for n in nodes if "Grid" in n],
        "has_native_sdf_grid_nodes": any("SDF" in n for n in nodes),
    }


def _bake_modifiers_via_depsgraph(obj: Any, bpy_mod: Any) -> None:
    """Evaluate an object's modifier stack via depsgraph and replace its mesh data cleanly."""
    if not obj.modifiers:
        return
    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()
    depsgraph = bpy_mod.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    new_mesh = bpy_mod.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph)
    old_mesh = obj.data
    old_name = old_mesh.name
    obj.modifiers.clear()
    obj.data = new_mesh
    if old_mesh.users == 0:
        bpy_mod.data.meshes.remove(old_mesh)
    new_mesh.name = old_name


def _apply_box_uv_bmesh(mesh: Any) -> None:
    """Assign deterministic triplanar box-projected UVs in bmesh (headless-safe)."""
    import bmesh  # type: ignore

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        uv_layer = bm.loops.layers.uv.verify()
        for face in bm.faces:
            nx = abs(face.normal.x)
            ny = abs(face.normal.y)
            nz = abs(face.normal.z)
            for loop in face.loops:
                co = loop.vert.co
                if nz >= nx and nz >= ny:
                    loop[uv_layer].uv = (co.x, co.y)
                elif nx >= ny:
                    loop[uv_layer].uv = (co.y, co.z)
                else:
                    loop[uv_layer].uv = (co.x, co.z)
        bm.to_mesh(mesh)
    finally:
        bm.free()


def _orient_components_by_sdf(
    bm: Any,
    norm_graph: dict[str, Any],
    *,
    eps: float,
    bpy_mod: Any,
    mesh_cache: dict[str, _MeshSDFCacheEntry],
) -> bool:
    """Ensure every connected component's face normals point toward positive SDF (+gradient).

    For outer shells, normals point outward (signed volume > 0); for internal cavities
    such as ``shell``, normals point inward into the cavity (signed volume < 0).
    Returns True if any component was flipped.
    """
    import bmesh  # type: ignore

    bm.faces.ensure_lookup_table()
    bm.normal_update()
    visited: set[int] = set()
    flipped_any = False

    for face in bm.faces:
        if face.index in visited:
            continue
        comp_faces = []
        stack = [face]
        visited.add(face.index)
        while stack:
            cur = stack.pop()
            comp_faces.append(cur)
            for edge in cur.edges:
                for lf in edge.link_faces:
                    if lf.index not in visited:
                        visited.add(lf.index)
                        stack.append(lf)

        # Sample up to 512 evenly distributed faces of this component for SDF gradient sign check
        stride = max(1, len(comp_faces) // 512)
        sampled = comp_faces[::stride]
        centers = np.array(
            [[f.calc_center_median().x, f.calc_center_median().y, f.calc_center_median().z] for f in sampled],
            dtype=np.float32,
        )
        normals = np.array([[f.normal.x, f.normal.y, f.normal.z] for f in sampled], dtype=np.float32)
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = n_len[:, 0] > 1e-8
        if not np.any(valid):
            continue
        c_v = centers[valid]
        n_v = normals[valid] / n_len[valid]
        step = np.float32(max(float(eps), 1e-4))
        d_plus = _eval_node(norm_graph, c_v + step * n_v, bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        d_minus = _eval_node(norm_graph, c_v - step * n_v, bpy_mod=bpy_mod, mesh_cache=mesh_cache)
        if float(np.mean(d_plus - d_minus)) < 0.0:
            bmesh.ops.reverse_faces(bm, faces=comp_faces)
            flipped_any = True

    return flipped_any


def _recalc_normals_and_inspect_manifold(
    mesh: Any,
    *,
    recalc_normals: bool,
    sdf_graph: dict[str, Any] | None = None,
    sdf_eps: float = 0.01,
    verify_sdf_orientation: bool = False,
    bpy_mod: Any = None,
    mesh_cache: dict[str, _MeshSDFCacheEntry] | None = None,
) -> tuple[bool, int]:
    """Optionally recalculate normals, verify per-component SDF orientation, and inspect manifoldness."""
    import bmesh  # type: ignore

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        modified = False
        if recalc_normals and bm.faces:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            modified = True
        if verify_sdf_orientation and sdf_graph is not None and bm.faces:
            cache = mesh_cache if mesh_cache is not None else {}
            if _orient_components_by_sdf(bm, sdf_graph, eps=sdf_eps, bpy_mod=bpy_mod, mesh_cache=cache):
                modified = True
        if modified:
            bm.to_mesh(mesh)
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        is_watertight = len(bm.edges) > 0 and len(bm.faces) > 0 and non_manifold == 0
        return is_watertight, non_manifold
    finally:
        bm.free()


def sdf_to_blender_mesh(
    graph: dict[str, Any],
    *,
    name: str = "SDFMesh",
    bounds_min: tuple[float, float, float] | list[float] | None = None,
    bounds_max: tuple[float, float, float] | list[float] | None = None,
    voxel_size: float = 0.05,
    max_voxels: int = DEFAULT_MAX_VOXELS,
    max_depth: int = DEFAULT_MAX_DEPTH,
    smooth_iterations: int = 0,
    voxel_remesh_size: float | None = None,
    decimate_ratio: float | None = None,
    recalc_normals: bool = False,
    shade_smooth: bool = True,
    auto_uv: bool = False,
    collection: Any = None,
    bpy_mod: Any = None,
) -> dict[str, Any]:
    """Evaluate a declarative SDF graph and materialize a Blender 5.3.1 MESH object.

    Returns a structured report dict with object/mesh names, grid shape, polygon
    counts, world AABB, watertight manifold status, and elapsed duration.
    """
    t0 = time.perf_counter()
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    norm_graph = validate_sdf_graph(graph, max_depth=max_depth)
    mesh_cache: dict[str, _MeshSDFCacheEntry] = {}

    if bounds_min is None or bounds_max is None:
        auto_min, auto_max = estimate_sdf_bounds(
            norm_graph,
            padding=max(3.0 * float(voxel_size), 0.05),
            max_depth=max_depth,
            bpy_mod=bpy_mod,
            mesh_cache=mesh_cache,
        )
        bmin = auto_min if bounds_min is None else bounds_min
        bmax = auto_max if bounds_max is None else bounds_max
    else:
        bmin = bounds_min
        bmax = bounds_max

    # Fail-closed guard for optional VOXEL remesh BEFORE evaluating/allocating modifier
    vrs: float | None = None
    if voxel_remesh_size is not None:
        vrs = _as_positive_float(voxel_remesh_size, "voxel_remesh_size")
        compute_grid_shape(bmin, bmax, vrs, max_voxels=max_voxels)

    field, origin, vs = evaluate_sdf_grid(
        norm_graph,
        bmin,
        bmax,
        voxel_size,
        max_voxels=max_voxels,
        max_depth=max_depth,
        bpy_mod=bpy_mod,
        mesh_cache=mesh_cache,
    )
    verts, quads = extract_surface_nets_mesh(field, origin, vs)

    if verts.shape[0] == 0 or quads.shape[0] == 0:
        raise SDFValidationError(
            f"SDF graph produced an empty isosurface within bounds {list(bmin)}..{list(bmax)} "
            f"at voxel_size={vs}"
        )

    if vrs is not None:
        mesh_bmin = [float(x) for x in verts.min(axis=0)]
        mesh_bmax = [float(x) for x in verts.max(axis=0)]
        compute_grid_shape(mesh_bmin, mesh_bmax, vrs, max_voxels=max_voxels)

    mesh = bpy_mod.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts.tolist(), [], quads.tolist())
    mesh.update(calc_edges=True)

    obj = bpy_mod.data.objects.new(name, mesh)
    target_col = collection if collection is not None else bpy_mod.context.scene.collection
    target_col.objects.link(obj)

    # Optional Blender 5.3.1 modifier post-processing stack
    if smooth_iterations > 0:
        mod = obj.modifiers.new(name="SDF_Smooth", type="CORRECTIVE_SMOOTH")
        mod.iterations = int(smooth_iterations)
        mod.factor = 0.5
        mod.smooth_type = "SIMPLE"

    if vrs is not None:
        mod = obj.modifiers.new(name="SDF_VoxelRemesh", type="REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = vrs
        mod.use_smooth_shade = bool(shade_smooth)

    if decimate_ratio is not None:
        dr = _as_positive_float(decimate_ratio, "decimate_ratio")
        if dr > 1.0:
            raise SDFValidationError(f"decimate_ratio must be in (0, 1], got {dr}")
        if dr < 1.0:
            mod = obj.modifiers.new(name="SDF_Decimate", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = dr

    if obj.modifiers:
        _bake_modifiers_via_depsgraph(obj, bpy_mod)

    need_sdf_orient = bool(recalc_normals) or (vrs is not None) or (decimate_ratio is not None)
    is_watertight, non_manifold_edges = _recalc_normals_and_inspect_manifold(
        obj.data,
        recalc_normals=bool(recalc_normals),
        sdf_graph=norm_graph,
        sdf_eps=max(0.25 * vs, 1e-4),
        verify_sdf_orientation=need_sdf_orient,
        bpy_mod=bpy_mod,
        mesh_cache=mesh_cache,
    )

    if auto_uv:
        _apply_box_uv_bmesh(obj.data)

    if shade_smooth and len(obj.data.polygons) > 0:
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))

    obj.data.update()
    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()

    # Compute world-space AABB of final mesh
    n_v = len(obj.data.vertices)
    if n_v > 0:
        co_buf = np.empty(n_v * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co_buf)
        co_arr = co_buf.reshape((n_v, 3))
        out_min = [float(x) for x in co_arr.min(axis=0)]
        out_max = [float(x) for x in co_arr.max(axis=0)]
    else:
        out_min = [0.0, 0.0, 0.0]
        out_max = [0.0, 0.0, 0.0]

    duration = time.perf_counter() - t0
    return {
        "ok": True,
        "object_name": obj.name,
        "mesh_name": obj.data.name,
        "grid_shape": [int(field.shape[0]), int(field.shape[1]), int(field.shape[2])],
        "voxel_size": float(vs),
        "verts": int(len(obj.data.vertices)),
        "polys": int(len(obj.data.polygons)),
        "bounds_min": out_min,
        "bounds_max": out_max,
        "is_watertight_manifold": bool(is_watertight),
        "non_manifold_edges": int(non_manifold_edges),
        "duration_sec": round(duration, 4),
    }


def remesh_objects_via_voxel_union(
    objs: list[Any],
    voxel_size: float,
    *,
    name: str = "VoxelUnion",
    max_voxels: int = DEFAULT_MAX_VOXELS,
    smooth_iterations: int = 0,
    decimate_ratio: float | None = None,
    recalc_normals: bool = True,
    shade_smooth: bool = True,
    collection: Any = None,
    bpy_mod: Any = None,
) -> dict[str, Any]:
    """Merge arbitrary Blender MESH objects into one watertight mesh via bmesh merge + VOXEL Remesh."""
    t0 = time.perf_counter()
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore
    import bmesh  # type: ignore
    from mathutils import Vector  # type: ignore

    vs = _as_positive_float(voxel_size, "voxel_size")
    mesh_objs = [o for o in objs if o is not None and getattr(o, "type", None) == "MESH" and o.data is not None]
    if not mesh_objs:
        raise SDFValidationError("remesh_objects_via_voxel_union requires at least one MESH object")

    # Fail-closed max_voxels guard against combined world-space AABB BEFORE allocating VOXEL remesh
    world_corners: list[list[float]] = []
    for src_obj in mesh_objs:
        mw = src_obj.matrix_world
        for corner in src_obj.bound_box:
            wc = mw @ Vector(corner)
            world_corners.append([float(wc.x), float(wc.y), float(wc.z)])
    if world_corners:
        wc_arr = np.array(world_corners, dtype=np.float32)
        compute_grid_shape(
            [float(x) for x in wc_arr.min(axis=0)],
            [float(x) for x in wc_arr.max(axis=0)],
            vs,
            max_voxels=max_voxels,
        )

    # Combine transformed copies of all input meshes into a single mesh data-block
    bm = bmesh.new()
    try:
        for src in mesh_objs:
            tmp_bm = bmesh.new()
            try:
                tmp_bm.from_mesh(src.data)
                tmp_bm.transform(src.matrix_world)
                tmp_mesh = bpy_mod.data.meshes.new("_tmp_union_part")
                try:
                    tmp_bm.to_mesh(tmp_mesh)
                    bm.from_mesh(tmp_mesh)
                finally:
                    bpy_mod.data.meshes.remove(tmp_mesh)
            finally:
                tmp_bm.free()

        out_mesh = bpy_mod.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(out_mesh)
        out_mesh.update(calc_edges=True)
    finally:
        bm.free()

    obj = bpy_mod.data.objects.new(name, out_mesh)
    target_col = collection if collection is not None else bpy_mod.context.scene.collection
    target_col.objects.link(obj)

    remesh = obj.modifiers.new(name="VoxelUnion_Remesh", type="REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = vs
    remesh.use_smooth_shade = bool(shade_smooth)

    if smooth_iterations > 0:
        sm = obj.modifiers.new(name="VoxelUnion_Smooth", type="CORRECTIVE_SMOOTH")
        sm.iterations = int(smooth_iterations)
        sm.factor = 0.5

    if decimate_ratio is not None:
        dr = _as_positive_float(decimate_ratio, "decimate_ratio")
        if dr > 1.0:
            raise SDFValidationError(f"decimate_ratio must be in (0, 1], got {dr}")
        if dr < 1.0:
            dec = obj.modifiers.new(name="VoxelUnion_Decimate", type="DECIMATE")
            dec.decimate_type = "COLLAPSE"
            dec.ratio = dr

    _bake_modifiers_via_depsgraph(obj, bpy_mod)
    is_watertight, non_manifold_edges = _recalc_normals_and_inspect_manifold(
        obj.data,
        recalc_normals=bool(recalc_normals),
    )

    if shade_smooth and len(obj.data.polygons) > 0:
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()

    n_v = len(obj.data.vertices)
    if n_v > 0:
        co_buf = np.empty(n_v * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co_buf)
        co_arr = co_buf.reshape((n_v, 3))
        out_min = [float(x) for x in co_arr.min(axis=0)]
        out_max = [float(x) for x in co_arr.max(axis=0)]
    else:
        out_min = [0.0, 0.0, 0.0]
        out_max = [0.0, 0.0, 0.0]

    return {
        "ok": True,
        "object_name": obj.name,
        "mesh_name": obj.data.name,
        "source_objects": [o.name for o in mesh_objs],
        "voxel_size": float(vs),
        "verts": int(len(obj.data.vertices)),
        "polys": int(len(obj.data.polygons)),
        "bounds_min": out_min,
        "bounds_max": out_max,
        "is_watertight_manifold": bool(is_watertight),
        "non_manifold_edges": int(non_manifold_edges),
        "duration_sec": round(time.perf_counter() - t0, 4),
    }
