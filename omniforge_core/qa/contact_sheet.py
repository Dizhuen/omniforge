"""Approval Gate contact-sheet and Reference-Anchored A/B comparison strip assembler (zero extra deps)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np

from ..textures.forge import read_png_rgba, write_png_rgba


def _resize_rgba_bilinear(arr: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Pure-numpy bilinear resize of a float32 (H, W, 4) array."""
    src_h, src_w, c = arr.shape
    if src_h == new_h and src_w == new_w:
        return arr

    y = np.linspace(0.0, max(0, src_h - 1), new_h, dtype=np.float32)
    x = np.linspace(0.0, max(0, src_w - 1), new_w, dtype=np.float32)

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)

    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    top = arr[y0[:, None], x0[None, :], :] * (1.0 - wx) + arr[y0[:, None], x1[None, :], :] * wx
    bot = arr[y1[:, None], x0[None, :], :] * (1.0 - wx) + arr[y1[:, None], x1[None, :], :] * wx
    return np.clip(top * (1.0 - wy) + bot * wy, 0.0, 1.0).astype(np.float32)


def build_ab_comparison_sheet(
    before_png: str | Path,
    after_png: str | Path,
    output_path: str | Path,
    *,
    reference_png: str | Path | None = None,
    divider_px: int = 6,
) -> Path:
    """Stitch BEFORE | AFTER (or REFERENCE | BEFORE | AFTER) horizontally at uniform height with crisp dividers."""
    ordered: list[Path] = []
    if reference_png is not None:
        ordered.append(Path(reference_png).resolve())
    ordered.append(Path(before_png).resolve())
    ordered.append(Path(after_png).resolve())

    for p in ordered:
        if not p.is_file():
            raise FileNotFoundError(f"A/B comparison input PNG not found: {p}")

    frames = [read_png_rgba(p) for p in ordered]
    target_h = max(int(f.shape[0]) for f in frames)
    resized: list[np.ndarray] = []
    for f in frames:
        h, w, _ = f.shape
        if h != target_h:
            new_w = max(1, int(round(w * (float(target_h) / float(h)))))
            resized.append(_resize_rgba_bilinear(f, target_h, new_w))
        else:
            resized.append(f)

    div = max(0, int(divider_px))
    total_w = sum(int(f.shape[1]) for f in resized) + div * (len(resized) - 1)
    canvas = np.zeros((target_h, total_w, 4), dtype=np.float32)
    # High-contrast neutral-light divider bar
    canvas[:, :, 0] = 0.86
    canvas[:, :, 1] = 0.87
    canvas[:, :, 2] = 0.90
    canvas[:, :, 3] = 1.0

    cursor_x = 0
    for idx, f in enumerate(resized):
        fw = int(f.shape[1])
        canvas[:, cursor_x : cursor_x + fw, :] = f
        cursor_x += fw
        if idx < len(resized) - 1:
            cursor_x += div

    return write_png_rgba(output_path, canvas)


def build_contact_sheet(
    image_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    cols: int = 2,
    bpy_mod=None,
) -> Path:
    """Stitch multiple rendered PNG views into a single Approval Gate contact-sheet PNG."""
    paths = [Path(p).resolve() for p in image_paths if Path(p).is_file()]
    if not paths:
        raise ValueError("No valid image paths provided for contact sheet")

    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    loaded = []
    try:
        for p in paths:
            img = bpy_mod.data.images.load(str(p), check_existing=False)
            w, h = img.size[0], img.size[1]
            arr = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
            loaded.append((img, arr))

        tile_h = max(a.shape[0] for _, a in loaded)
        tile_w = max(a.shape[1] for _, a in loaded)
        n = len(loaded)
        grid_cols = max(1, min(int(cols), n))
        grid_rows = math.ceil(n / grid_cols)

        pad = 6
        sheet_w = grid_cols * tile_w + (grid_cols + 1) * pad
        sheet_h = grid_rows * tile_h + (grid_rows + 1) * pad
        # Dark neutral slate background
        canvas = np.zeros((sheet_h, sheet_w, 4), dtype=np.float32)
        canvas[:, :, 0] = 0.08
        canvas[:, :, 1] = 0.09
        canvas[:, :, 2] = 0.11
        canvas[:, :, 3] = 1.0

        for idx, (_, arr) in enumerate(loaded):
            r = idx // grid_cols
            c = idx % grid_cols
            # Blender image origin is bottom-left; place row 0 at the top
            y0 = sheet_h - (r + 1) * (tile_h + pad)
            x0 = pad + c * (tile_w + pad)
            h, w, _ = arr.shape
            canvas[y0 : y0 + h, x0 : x0 + w, :] = arr

        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        sheet_img = bpy_mod.data.images.new(
            name="__omniforge_contact_sheet",
            width=sheet_w,
            height=sheet_h,
            alpha=True,
        )
        try:
            sheet_img.pixels.foreach_set(canvas.ravel())
            sheet_img.filepath_raw = str(out_p)
            sheet_img.file_format = "PNG"
            sheet_img.save()
        finally:
            bpy_mod.data.images.remove(sheet_img)

        return out_p
    finally:
        for img, _ in loaded:
            bpy_mod.data.images.remove(img)
