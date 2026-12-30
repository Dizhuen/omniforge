"""Pure-numpy Texture Forge: seamless PBR synthesis and alpha cutout (zero external image deps)."""

from __future__ import annotations

import hashlib
import os
import struct
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class PBRMaterialPack:
    """Paths, integrity digests, and tiling metrics for a synthesized 4-map PBR texture pack."""

    albedo_path: Path
    height_path: Path
    normal_path: Path
    roughness_path: Path
    sha256: dict[str, str]
    width: int
    height: int
    seam_delta_before: float
    seam_delta_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "albedo_path": str(self.albedo_path),
            "height_path": str(self.height_path),
            "normal_path": str(self.normal_path),
            "roughness_path": str(self.roughness_path),
            "sha256": dict(self.sha256),
            "width": int(self.width),
            "height": int(self.height),
            "seam_delta_before": round(float(self.seam_delta_before), 6),
            "seam_delta_after": round(float(self.seam_delta_after), 6),
        }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def write_png_rgba(path: str | Path, rgba: np.ndarray) -> Path:
    """Atomically write a float32 [0..1] or uint8 (H, W, 4) array to an 8-bit RGBA PNG (top-to-bottom)."""
    arr = np.asarray(rgba)
    if arr.ndim == 2:
        gray = arr
        alpha = np.ones_like(gray, dtype=np.float32) if gray.dtype != np.uint8 else np.full_like(gray, 255)
        arr = np.stack([gray, gray, gray, alpha], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        alpha = (
            np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
            if arr.dtype == np.uint8
            else np.ones((arr.shape[0], arr.shape[1], 1), dtype=np.float32)
        )
        arr = np.concatenate([arr, alpha], axis=-1)
    elif arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA array, got shape {arr.shape}")

    if arr.dtype == np.uint8:
        u8 = np.ascontiguousarray(arr)
    else:
        u8 = np.ascontiguousarray(np.round(np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8))

    height, width, _ = u8.shape
    if height <= 0 or width <= 0:
        raise ValueError(f"Cannot write empty PNG of shape {(height, width)}")

    # Prepend filter byte 0 (None) to each scanline
    filter_col = np.zeros((height, 1), dtype=np.uint8)
    raw_scanlines = np.concatenate([filter_col, u8.reshape(height, width * 4)], axis=1).tobytes()
    compressed = zlib.compress(raw_scanlines, level=6)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )

    dest = Path(path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_bytes(png_bytes)
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dest


def _read_png_via_bpy(path: Path) -> np.ndarray:
    """Fallback PNG reader via bpy.data.images for paletted/interlaced/16-bit PNGs."""
    import bpy  # type: ignore

    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"Failed to decode PNG via bpy: {path}")
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        # Blender stores pixels bottom-to-top; flip vertically to standard top-to-bottom
        return np.ascontiguousarray(buf.reshape((h, w, 4))[::-1, :, :])
    finally:
        bpy.data.images.remove(img)


def read_png_rgba(path: str | Path) -> np.ndarray:
    """Read a PNG file into a float32 [0..1] (H, W, 4) array (top-to-bottom) using stdlib zlib+struct."""
    p = Path(path).resolve()
    raw = p.read_bytes()
    if raw[:8] != _PNG_SIGNATURE:
        raise ValueError(f"Not a valid PNG file: {p}")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_chunks: list[bytes] = []

    while pos < len(raw):
        if pos + 8 > len(raw):
            break
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _flt, interlace = struct.unpack(">IIBBBBB", data[:13])
        elif ctype == b"IDAT":
            idat_chunks.append(data)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions ({width}x{height}): {p}")

    if interlace != 0 or bit_depth != 8 or color_type not in (0, 2, 4, 6):
        return _read_png_via_bpy(p)

    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    channels = channels_map[color_type]
    stride = width * channels
    decompressed = zlib.decompress(b"".join(idat_chunks))
    expected_len = height * (stride + 1)
    if len(decompressed) < expected_len:
        raise ValueError(f"Truncated PNG IDAT payload in {p}: got {len(decompressed)}, expected {expected_len}")

    out = np.empty((height, stride), dtype=np.uint8)
    prev = bytearray(stride)
    offset = 0

    for y in range(height):
        flt = decompressed[offset]
        offset += 1
        row = bytearray(decompressed[offset : offset + stride])
        offset += stride

        if flt == 0:
            pass
        elif flt == 1:
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = row[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                pa = abs(b - c)
                pb = abs(a - c)
                pc = abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {flt} in {p}")

        out[y, :] = np.frombuffer(row, dtype=np.uint8)
        prev = row

    arr_f = out.reshape((height, width, channels)).astype(np.float32) / 255.0
    if color_type == 6:
        return arr_f
    if color_type == 2:
        alpha = np.ones((height, width, 1), dtype=np.float32)
        return np.concatenate([arr_f, alpha], axis=-1)
    if color_type == 0:
        gray = arr_f[:, :, 0:1]
        alpha = np.ones((height, width, 1), dtype=np.float32)
        return np.concatenate([gray, gray, gray, alpha], axis=-1)
    # color_type == 4 (grayscale + alpha)
    gray = arr_f[:, :, 0:1]
    alpha = arr_f[:, :, 1:2]
    return np.concatenate([gray, gray, gray, alpha], axis=-1)


def _ensure_rgba_float(rgba: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgba, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr, np.ones_like(arr)], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        arr = np.concatenate([arr, np.ones((arr.shape[0], arr.shape[1], 1), dtype=np.float32)], axis=-1)
    elif arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) or (H, W, 3) array, got shape {arr.shape}")
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def compute_seam_delta(rgba: np.ndarray) -> float:
    """Compute mean absolute RGB discontinuity between opposite X and Y boundary edges."""
    arr = _ensure_rgba_float(rgba)
    rgb = arr[:, :, :3]
    dx = float(np.mean(np.abs(rgb[:, 0, :] - rgb[:, -1, :])))
    dy = float(np.mean(np.abs(rgb[0, :, :] - rgb[-1, :, :])))
    return 0.5 * (dx + dy)


def make_seamless_tile(
    rgba: np.ndarray,
    blend_fraction: float = 0.2,
) -> tuple[np.ndarray, dict[str, float]]:
    """Eliminate visible border seams via half-period shift and raised-cosine edge cross-blending.

    Preserves 100% original sharpness in the interior while smoothly blending the border band
    with the half-period shifted image so opposite edges become continuous.
    """
    if not (0.0 < float(blend_fraction) <= 0.5):
        raise ValueError(f"blend_fraction must be in (0, 0.5], got {blend_fraction!r}")

    arr = _ensure_rgba_float(rgba)
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        raise ValueError(f"Image too small for seamless tiling: {(h, w)}")

    seam_before = compute_seam_delta(arr)
    shifted = np.roll(arr, shift=(h // 2, w // 2), axis=(0, 1))

    margin_x = max(1, min(int(round(w * float(blend_fraction))), max(1, w // 2 - 1)))
    margin_y = max(1, min(int(round(h * float(blend_fraction))), max(1, h // 2 - 1)))

    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    dist_x = np.minimum(xs, (w - 1) - xs)
    dist_y = np.minimum(ys, (h - 1) - ys)

    tx = np.clip(dist_x / float(margin_x), 0.0, 1.0)
    ty = np.clip(dist_y / float(margin_y), 0.0, 1.0)

    # C1-continuous raised-cosine window: 0.0 at outer border, 1.0 throughout the interior
    wx = 0.5 * (1.0 - np.cos(np.pi * tx))
    wy = 0.5 * (1.0 - np.cos(np.pi * ty))
    weight = (wy[:, None] * wx[None, :])[:, :, None].astype(np.float32)

    out = np.clip(weight * arr + (1.0 - weight) * shifted, 0.0, 1.0).astype(np.float32)
    seam_after = compute_seam_delta(out)

    return out, {
        "seam_delta_before": float(seam_before),
        "seam_delta_after": float(seam_after),
        "blend_fraction": float(blend_fraction),
    }


def _cyclic_gaussian3x3(img: np.ndarray) -> np.ndarray:
    """Cyclic 3x3 Gaussian-weighted smoothing kernel [[1,2,1],[2,4,2],[1,2,1]] / 16."""
    c = img
    n = np.roll(img, 1, axis=0)
    s = np.roll(img, -1, axis=0)
    w = np.roll(img, 1, axis=1)
    e = np.roll(img, -1, axis=1)
    nw = np.roll(n, 1, axis=1)
    ne = np.roll(n, -1, axis=1)
    sw = np.roll(s, 1, axis=1)
    se = np.roll(s, -1, axis=1)
    return (4.0 * c + 2.0 * (n + s + w + e) + (nw + ne + sw + se)) * (1.0 / 16.0)


def _cyclic_box3x3(img: np.ndarray) -> np.ndarray:
    """Cyclic 3x3 uniform box filter."""
    acc = np.zeros_like(img, dtype=np.float32)
    for dy in (-1, 0, 1):
        shifted_y = np.roll(img, dy, axis=0)
        for dx in (-1, 0, 1):
            acc += np.roll(shifted_y, dx, axis=1)
    return acc * (1.0 / 9.0)


def _synthesize_height_map(rgb: np.ndarray) -> np.ndarray:
    """Derive a normalized [0..1] heightmap from perceptual luminance with light 3x3 cyclic smoothing."""
    luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(np.float32)
    smooth = _cyclic_gaussian3x3(luma)
    h_min = float(np.min(smooth))
    h_max = float(np.max(smooth))
    span = h_max - h_min
    if span <= 1e-6:
        return np.full_like(smooth, 0.5, dtype=np.float32)
    return np.clip((smooth - h_min) / span, 0.0, 1.0).astype(np.float32)


def _synthesize_normal_map(height: np.ndarray, normal_strength: float = 2.0) -> np.ndarray:
    """Compute tangent-space OpenGL normal map via cyclic Sobel derivatives on height."""
    h = height.astype(np.float32)
    # Cyclic Sobel kernels (normalized by 8)
    tl = np.roll(np.roll(h, 1, axis=0), 1, axis=1)
    tc = np.roll(h, 1, axis=0)
    tr = np.roll(np.roll(h, 1, axis=0), -1, axis=1)
    ml = np.roll(h, 1, axis=1)
    mr = np.roll(h, -1, axis=1)
    bl = np.roll(np.roll(h, -1, axis=0), 1, axis=1)
    bc = np.roll(h, -1, axis=0)
    br = np.roll(np.roll(h, -1, axis=0), -1, axis=1)

    dx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * (1.0 / 8.0)
    dy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * (1.0 / 8.0)

    strength = float(normal_strength)
    nx = -dx * strength
    # Top-to-bottom buffer: dy > 0 means height rises downward, so OpenGL +Y normal points upward (+dy)
    ny = dy * strength
    nz = np.ones_like(h, dtype=np.float32)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx = nx * inv_len
    ny = ny * inv_len
    nz = nz * inv_len

    # Map [-1, 1] -> [0, 1]; since nz > 0 strictly, blue channel is strictly > 0.5
    r = np.clip(0.5 * nx + 0.5, 0.0, 1.0)
    g = np.clip(0.5 * ny + 0.5, 0.0, 1.0)
    b = np.clip(0.5 * nz + 0.5, 0.504, 1.0)
    a = np.ones_like(h, dtype=np.float32)
    return np.stack([r, g, b, a], axis=-1).astype(np.float32)


def _synthesize_roughness_map(
    height: np.ndarray,
    roughness_range: tuple[float, float] = (0.25, 0.85),
    invert_roughness: bool = False,
) -> np.ndarray:
    """Compute roughness map from height + local high-frequency variance, strictly clamped to roughness_range."""
    r_min = float(roughness_range[0])
    r_max = float(roughness_range[1])
    if not (0.0 <= r_min <= r_max <= 1.0):
        raise ValueError(f"Invalid roughness_range {roughness_range!r}; expected 0.0 <= min <= max <= 1.0")

    mean_h = _cyclic_box3x3(height)
    mean_h2 = _cyclic_box3x3(height * height)
    local_std = np.sqrt(np.maximum(0.0, mean_h2 - mean_h * mean_h))
    std_max = float(np.max(local_std))
    norm_std = (local_std / std_max) if std_max > 1e-6 else np.zeros_like(local_std)

    raw = np.clip(0.65 * (1.0 - height) + 0.35 * norm_std, 0.0, 1.0)
    if invert_roughness:
        raw = 1.0 - raw

    # Shrink slightly inward to 8-bit quantization grid so PNG round-trip stays strictly within [r_min, r_max]
    q_min = np.ceil(r_min * 255.0) / 255.0
    q_max = np.floor(r_max * 255.0) / 255.0
    if q_min <= q_max:
        mapped = q_min + raw * (q_max - q_min)
    else:
        mapped = np.full_like(raw, 0.5 * (r_min + r_max))
    return np.clip(mapped, r_min, r_max).astype(np.float32)


def synthesize_pbr_pack(
    albedo_path: str | Path,
    output_dir: str | Path,
    *,
    make_tileable: bool = True,
    normal_strength: float = 2.0,
    roughness_range: tuple[float, float] = (0.25, 0.85),
    invert_roughness: bool = False,
) -> PBRMaterialPack:
    """Synthesize albedo, height, tangent-space normal, and roughness PNG maps from a 2D image."""
    src = Path(albedo_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source albedo PNG not found: {src}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rgba = read_png_rgba(src)
    h, w, _ = rgba.shape
    seam_before = compute_seam_delta(rgba)

    if make_tileable:
        albedo_rgba, tile_metrics = make_seamless_tile(rgba)
        seam_after = float(tile_metrics["seam_delta_after"])
    else:
        albedo_rgba = rgba
        seam_after = seam_before

    height_map = _synthesize_height_map(albedo_rgba[:, :, :3])
    normal_rgba = _synthesize_normal_map(height_map, normal_strength=normal_strength)
    roughness_map = _synthesize_roughness_map(
        height_map,
        roughness_range=roughness_range,
        invert_roughness=invert_roughness,
    )

    albedo_out = write_png_rgba(out_dir / "albedo.png", albedo_rgba)
    height_out = write_png_rgba(out_dir / "height.png", height_map)
    normal_out = write_png_rgba(out_dir / "normal.png", normal_rgba)
    roughness_out = write_png_rgba(out_dir / "roughness.png", roughness_map)

    return PBRMaterialPack(
        albedo_path=albedo_out,
        height_path=height_out,
        normal_path=normal_out,
        roughness_path=roughness_out,
        sha256={
            "albedo": _sha256_file(albedo_out),
            "height": _sha256_file(height_out),
            "normal": _sha256_file(normal_out),
            "roughness": _sha256_file(roughness_out),
        },
        width=int(w),
        height=int(h),
        seam_delta_before=float(seam_before),
        seam_delta_after=float(seam_after),
    )


def _dilate_foreground_rgb(rgb: np.ndarray, opaque_mask: np.ndarray, passes: int = 4) -> np.ndarray:
    """Propagate opaque foreground RGB outward into boundary/transparent pixels to remove halo fringing."""
    fg_rgb = rgb.copy()
    valid = opaque_mask.astype(np.float32)

    for _ in range(passes):
        num = np.zeros_like(fg_rgb, dtype=np.float32)
        den = np.zeros_like(valid, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                # Non-wrapping shifted slices to avoid bleeding across image borders
                y_src_s = max(0, -dy)
                y_src_e = rgb.shape[0] - max(0, dy)
                x_src_s = max(0, -dx)
                x_src_e = rgb.shape[1] - max(0, dx)

                y_dst_s = max(0, dy)
                y_dst_e = rgb.shape[0] - max(0, -dy)
                x_dst_s = max(0, dx)
                x_dst_e = rgb.shape[1] - max(0, -dx)

                w_slice = valid[y_src_s:y_src_e, x_src_s:x_src_e]
                num[y_dst_s:y_dst_e, x_dst_s:x_dst_e, :] += (
                    fg_rgb[y_src_s:y_src_e, x_src_s:x_src_e, :] * w_slice[:, :, None]
                )
                den[y_dst_s:y_dst_e, x_dst_s:x_dst_e] += w_slice

        fillable = (valid < 0.5) & (den > 1e-6)
        if not np.any(fillable):
            break
        fg_rgb[fillable] = num[fillable] / den[fillable, None]
        valid[fillable] = 1.0

    return fg_rgb


def _erode_alpha_3x3(alpha: np.ndarray, passes: int = 1) -> np.ndarray:
    """Perform 3x3 morphological minimum erosion on a float32 alpha mask (edge-clamped)."""
    out = alpha.astype(np.float32, copy=True)
    h, w = out.shape
    for _ in range(max(0, int(passes))):
        padded = np.pad(out, 1, mode="edge")
        eroded = padded[1 : 1 + h, 1 : 1 + w].copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                eroded = np.minimum(eroded, padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w])
        out = eroded
    return out


def _detect_chroma_key_mode(bg_rgb: np.ndarray) -> tuple[str | None, float]:
    """Detect magenta, green, or blue chroma-key background and its dominant chroma strength."""
    r, g, b = float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2])
    sat = max(r, g, b) - min(r, g, b)
    if sat < 0.45:
        return None, 0.0
    magenta_strength = min(r, b) - g
    if magenta_strength >= 0.35 and r > 0.55 and b > 0.55:
        return "magenta", magenta_strength
    green_strength = g - max(r, b)
    if green_strength >= 0.35 and g > 0.55:
        return "green", green_strength
    blue_strength = b - max(r, g)
    if blue_strength >= 0.35 and b > 0.55:
        return "blue", blue_strength
    return None, 0.0


def _compute_chroma_spill(rgb: np.ndarray, mode: str) -> np.ndarray:
    if mode == "magenta":
        return np.maximum(0.0, np.minimum(rgb[:, :, 0], rgb[:, :, 2]) - rgb[:, :, 1]).astype(np.float32)
    if mode == "green":
        return np.maximum(0.0, rgb[:, :, 1] - np.maximum(rgb[:, :, 0], rgb[:, :, 2])).astype(np.float32)
    if mode == "blue":
        return np.maximum(0.0, rgb[:, :, 2] - np.maximum(rgb[:, :, 0], rgb[:, :, 1])).astype(np.float32)
    return np.zeros(rgb.shape[:2], dtype=np.float32)


def extract_alpha_cutout(
    image_path: str | Path,
    output_png_path: str | Path,
    *,
    bg_color: tuple[float, float, float] | None = None,
    threshold: float = 0.14,
    feather: float = 0.05,
    despill: bool = True,
    alpha_erode_px: int = 1,
) -> dict[str, Any]:
    """Extract a clean RGBA alpha cutout for foliage cards or signs with morphological erosion and chroma despill."""
    src = Path(image_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source image for alpha cutout not found: {src}")

    rgba = read_png_rgba(src)
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].copy()

    if bg_color is None:
        border_pixels = np.concatenate(
            [
                rgb[0, :, :],
                rgb[-1, :, :],
                rgb[:, 0, :],
                rgb[:, -1, :],
            ],
            axis=0,
        )
        detected_bg = np.median(border_pixels, axis=0).astype(np.float32)
    else:
        bg_arr = np.asarray(bg_color, dtype=np.float32)
        if bg_arr.shape != (3,):
            raise ValueError(f"bg_color must be a 3-tuple (R, G, B), got {bg_color!r}")
        if float(np.max(bg_arr)) > 1.5:
            bg_arr = bg_arr / 255.0
        detected_bg = np.clip(bg_arr, 0.0, 1.0)

    dist = np.linalg.norm(rgb - detected_bg[None, None, :], axis=-1)
    lo = max(0.0, float(threshold) - float(feather))
    hi = max(lo + 1e-6, float(threshold) + float(feather))
    t = np.clip((dist - lo) / (hi - lo), 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    alpha[dist <= lo] = 0.0
    alpha[dist >= hi] = 1.0

    chroma_mode, chroma_strength = _detect_chroma_key_mode(detected_bg)
    spill = _compute_chroma_spill(rgb, chroma_mode) if chroma_mode is not None else None
    if chroma_mode is not None and spill is not None and chroma_strength > 1e-6:
        # Suppress alpha on heavily chroma-contaminated transition/noisy pixels (e.g. JPEG/AI blurred chroma edge)
        spill_norm = spill / chroma_strength
        chroma_keep = np.clip((0.50 - spill_norm) / 0.30, 0.0, 1.0)
        chroma_alpha = (chroma_keep * chroma_keep * (3.0 - 2.0 * chroma_keep)).astype(np.float32)
        alpha = np.minimum(alpha, chroma_alpha)

    effective_erode_px = int(alpha_erode_px) if (chroma_mode is not None or int(alpha_erode_px) > 1) else 0
    if effective_erode_px > 0:
        alpha = _erode_alpha_3x3(alpha, passes=effective_erode_px)

    if despill:
        core_mask = alpha >= 0.98
        if spill is not None:
            clean_core = core_mask & (spill <= 0.05)
            if np.any(clean_core):
                core_mask = clean_core
        if not np.any(core_mask):
            core_mask = alpha >= 0.95
        if np.any(core_mask):
            # Erode core_mask up to 4px (stopping before empty) so dilation seeds strictly from clean interior FG
            seed_mask = core_mask.copy()
            for _ in range(4):
                eroded = seed_mask.copy()
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    shifted = np.roll(np.roll(seed_mask, dy, axis=0), dx, axis=1)
                    if dy == 1:
                        shifted[0, :] = seed_mask[0, :]
                    elif dy == -1:
                        shifted[-1, :] = seed_mask[-1, :]
                    if dx == 1:
                        shifted[:, 0] = seed_mask[:, 0]
                    elif dx == -1:
                        shifted[:, -1] = seed_mask[:, -1]
                    eroded &= shifted
                if np.any(eroded):
                    seed_mask = eroded
                else:
                    break

            dilated_fg = _dilate_foreground_rgb(rgb, seed_mask, passes=16)
            replace_mask = alpha < 0.98
            if spill is not None:
                replace_mask = replace_mask | (spill > 0.05)
            rgb[replace_mask] = np.clip(dilated_fg[replace_mask], 0.0, 1.0)

            # Secondary channel-level chroma despill on any remaining border spill
            if chroma_mode is not None:
                post_spill = _compute_chroma_spill(rgb, chroma_mode)
                spilled_px = post_spill > 0.02
                if np.any(spilled_px):
                    if chroma_mode == "magenta":
                        g_ref = rgb[spilled_px, 1]
                        rgb[spilled_px, 0] = np.minimum(rgb[spilled_px, 0], g_ref)
                        rgb[spilled_px, 2] = np.minimum(rgb[spilled_px, 2], g_ref)
                    elif chroma_mode == "green":
                        rb_max = np.maximum(rgb[spilled_px, 0], rgb[spilled_px, 2])
                        rgb[spilled_px, 1] = np.minimum(rgb[spilled_px, 1], rb_max)
                    elif chroma_mode == "blue":
                        rg_max = np.maximum(rgb[spilled_px, 0], rgb[spilled_px, 1])
                        rgb[spilled_px, 2] = np.minimum(rgb[spilled_px, 2], rg_max)

    out_rgba = np.concatenate([rgb, alpha[:, :, None]], axis=-1).astype(np.float32)
    out_path = write_png_rgba(output_png_path, out_rgba)

    opaque_ratio = float(np.mean(alpha >= 0.95))
    transparent_ratio = float(np.mean(alpha <= 0.05))
    return {
        "output_path": str(out_path),
        "width": int(w),
        "height": int(h),
        "opaque_ratio": round(opaque_ratio, 6),
        "transparent_ratio": round(transparent_ratio, 6),
        "detected_bg_rgb": [round(float(c), 4) for c in detected_bg],
        "chroma_key_mode": chroma_mode,
        "alpha_erode_px": int(effective_erode_px),
        "sha256": _sha256_file(out_path),
    }
