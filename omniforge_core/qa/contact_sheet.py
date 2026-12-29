"""Approval Gate contact-sheet assembler using Blender's built-in image API (zero extra deps)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence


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

    import numpy as np  # bundled with bpy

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
