"""OmniForge Texture Forge: seamless PBR synthesis, alpha foliage cutout, and Blender 5.3.1 material/displace helpers."""

from .blender_pbr import apply_heightmap_displace, build_pbr_material_from_pack
from .forge import (
    PBRMaterialPack,
    compute_seam_delta,
    extract_alpha_cutout,
    make_seamless_tile,
    read_png_rgba,
    synthesize_pbr_pack,
    write_png_rgba,
)

__all__ = [
    "PBRMaterialPack",
    "apply_heightmap_displace",
    "build_pbr_material_from_pack",
    "compute_seam_delta",
    "extract_alpha_cutout",
    "make_seamless_tile",
    "read_png_rgba",
    "synthesize_pbr_pack",
    "write_png_rgba",
]
