"""Live Phase 4A Part 1 tests on bpy==5.3.1: Texture Forge (seamless PBR, alpha cutout, Blender PBR, Displace, CLI/MCP)."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import bpy
import bmesh
import numpy as np

from omniforge_core.textures import (
    apply_heightmap_displace,
    build_pbr_material_from_pack,
    extract_alpha_cutout,
    make_seamless_tile,
    read_png_rgba,
    synthesize_pbr_pack,
    write_png_rgba,
)


def _make_seamed_texture(size: int = 96) -> np.ndarray:
    """Create a synthetic texture with sharp left/right and top/bottom edge jumps + center detail."""
    ys = np.broadcast_to(np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None], (size, size))
    xs = np.broadcast_to(np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :], (size, size))
    r = np.clip(0.1 + 0.85 * xs + 0.05 * np.sin(16.0 * np.pi * xs), 0.0, 1.0)
    g = np.clip(0.1 + 0.85 * ys + 0.05 * np.cos(16.0 * np.pi * ys), 0.0, 1.0)
    b = np.clip(0.2 + 0.6 * (0.5 * xs + 0.5 * ys), 0.0, 1.0)
    a = np.ones((size, size), dtype=np.float32)
    return np.stack([r, g, b, a], axis=-1)


def _make_leaf_on_light_bg(size: int = 96) -> np.ndarray:
    """Create a synthetic green leaf + stem on a bright off-white studio background."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx - size * 0.5) / (size * 0.5)
    ny = (yy - size * 0.5) / (size * 0.5)

    # Off-white background
    rgba = np.zeros((size, size, 4), dtype=np.float32)
    rgba[:, :, 0] = 0.94
    rgba[:, :, 1] = 0.95
    rgba[:, :, 2] = 0.93
    rgba[:, :, 3] = 1.0

    # Elliptical leaf in center + narrow stem
    leaf_dist = (nx / 0.42) ** 2 + (ny / 0.58) ** 2
    leaf_mask = leaf_dist <= 1.0
    stem_mask = (np.abs(nx) <= 0.04) & (ny >= 0.45) & (ny <= 0.82)
    fg = leaf_mask | stem_mask

    rgba[fg, 0] = 0.14
    rgba[fg, 1] = 0.56
    rgba[fg, 2] = 0.18
    # Soft anti-aliased fringe ring around leaf to exercise despill
    fringe = (leaf_dist > 1.0) & (leaf_dist <= 1.12)
    rgba[fringe, 0] = 0.58
    rgba[fringe, 1] = 0.78
    rgba[fringe, 2] = 0.56
    return rgba


def test_make_seamless_tile_reduces_seam_discontinuity_and_preserves_center():
    src = _make_seamed_texture(96)
    tiled, metrics = make_seamless_tile(src, blend_fraction=0.2)

    assert tiled.shape == src.shape
    assert tiled.dtype == np.float32
    assert metrics["seam_delta_before"] > 0.3
    assert metrics["seam_delta_after"] < metrics["seam_delta_before"] * 0.35

    # Center interior must preserve original sharpness verbatim
    c0, c1 = 36, 60
    assert np.allclose(tiled[c0:c1, c0:c1, :3], src[c0:c1, c0:c1, :3], atol=1e-5)


def test_synthesize_pbr_pack_normals_and_roughness_math(tmp_path: Path):
    # 1. Flat image -> normal is (0.5, 0.5, 1.0) +/- 0.01
    flat = np.full((48, 48, 4), [0.42, 0.42, 0.42, 1.0], dtype=np.float32)
    flat_png = write_png_rgba(tmp_path / "flat.png", flat)
    flat_pack = synthesize_pbr_pack(flat_png, tmp_path / "flat_out", make_tileable=False, normal_strength=2.0)

    n_flat = read_png_rgba(flat_pack.normal_path)
    assert np.allclose(n_flat[:, :, 0], 0.5, atol=0.01)
    assert np.allclose(n_flat[:, :, 1], 0.5, atol=0.01)
    assert np.allclose(n_flat[:, :, 2], 1.0, atol=0.01)

    # 2. Linear X gradient -> R != 0.5 in interior and B > 0.5 everywhere
    size = 64
    xs = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    grad_rgb = np.repeat(xs, size, axis=0)
    grad = np.stack([grad_rgb, grad_rgb, grad_rgb, np.ones_like(grad_rgb)], axis=-1)
    grad_png = write_png_rgba(tmp_path / "grad_x.png", grad)
    r_range = (0.30, 0.78)
    grad_pack = synthesize_pbr_pack(
        grad_png,
        tmp_path / "grad_out",
        make_tileable=False,
        normal_strength=4.0,
        roughness_range=r_range,
    )

    n_grad = read_png_rgba(grad_pack.normal_path)
    interior_r = n_grad[4:-4, 4:-4, 0]
    assert np.all(np.abs(interior_r - 0.5) > 0.01), "Linear X gradient must shift normal R channel away from 0.5"
    assert float(np.min(n_grad[:, :, 2])) > 0.5, "Tangent-space normal blue channel must be strictly > 0.5"

    # 3. Roughness strictly within roughness_range even after 8-bit PNG quantization
    rough = read_png_rgba(grad_pack.roughness_path)[:, :, 0]
    assert float(np.min(rough)) >= r_range[0] - 1e-6
    assert float(np.max(rough)) <= r_range[1] + 1e-6
    assert len(grad_pack.sha256) == 4
    assert all(len(v) == 64 for v in grad_pack.sha256.values())


def test_extract_alpha_cutout_foliage_and_despill(tmp_path: Path):
    leaf = _make_leaf_on_light_bg(96)
    src_png = write_png_rgba(tmp_path / "leaf_src.png", leaf)
    out_png = tmp_path / "leaf_cutout.png"

    metrics = extract_alpha_cutout(src_png, out_png, bg_color=None, threshold=0.14, feather=0.05, despill=True)
    assert out_png.is_file()
    assert 0.05 < metrics["opaque_ratio"] < 0.8
    assert metrics["transparent_ratio"] > 0.2
    assert len(metrics["sha256"]) == 64

    cut = read_png_rgba(out_png)
    # Corners must be strictly transparent (alpha == 0.0)
    for cy, cx in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert float(cut[cy, cx, 3]) == 0.0
    # Center of leaf must be strictly opaque (alpha == 1.0)
    assert float(cut[48, 48, 3]) == 1.0


def test_blender_pbr_material_and_heightmap_displace_live_bpy(tmp_path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Synthesize a rich high-contrast tiled PBR pack + alpha cutout
    src = _make_seamed_texture(64)
    src_png = write_png_rgba(tmp_path / "brick_src.png", src)
    pack = synthesize_pbr_pack(src_png, tmp_path / "pbr_pack", make_tileable=True, normal_strength=2.5)
    assert pack.seam_delta_after < pack.seam_delta_before * 0.35

    leaf_png = write_png_rgba(tmp_path / "leaf.png", _make_leaf_on_light_bg(64))
    cutout_png = tmp_path / "leaf_alpha.png"
    extract_alpha_cutout(leaf_png, cutout_png)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mat = build_pbr_material_from_pack(
            "ForgeBrickPBR",
            pack,
            uv_scale=(2.0, 2.0),
            alpha_cutout_path=cutout_png,
            pack_images=True,
            bpy_mod=bpy,
        )
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 0, f"Unexpected DeprecationWarnings: {dep_warnings}"

    nodes = mat.node_tree.nodes
    bsdf = next(n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    tex_nodes = {n.name: n for n in nodes if n.bl_idname == "ShaderNodeTexImage"}
    assert set(tex_nodes.keys()) >= {"Albedo", "Roughness", "Normal", "AlphaCutout"}

    assert tex_nodes["Albedo"].image.colorspace_settings.name == "sRGB"
    assert tex_nodes["Roughness"].image.colorspace_settings.name == "Non-Color"
    assert tex_nodes["Normal"].image.colorspace_settings.name == "Non-Color"
    for tn in tex_nodes.values():
        assert tuple(tn.image.size) != (0, 0)
        assert tn.image.packed_file is not None

    assert bsdf.inputs["Base Color"].is_linked
    assert bsdf.inputs["Roughness"].is_linked
    assert bsdf.inputs["Normal"].is_linked
    assert bsdf.inputs["Normal"].links[0].from_node.bl_idname == "ShaderNodeNormalMap"
    assert bsdf.inputs["Alpha"].is_linked

    # Live heightmap Displace on a 2x2m subdivided plane
    mesh = bpy.data.meshes.new("DisplacePlaneMesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    bm.to_mesh(mesh)
    bm.free()
    plane = bpy.data.objects.new("DisplacePlane", mesh)
    plane.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(plane)

    disp_metrics = apply_heightmap_displace(
        plane,
        pack.height_path,
        strength=0.12,
        mid_level=0.5,
        subdiv_levels=3,
        apply_modifiers=False,
        bpy_mod=bpy,
    )
    assert disp_metrics["subsurf_type"] == "SIMPLE"
    assert disp_metrics["vertex_count"] > 64
    assert disp_metrics["max_displacement"] > 0.015, (
        f"Expected real 3D displacement > 0.015 m, got {disp_metrics}"
    )

    # Also test baking modifiers into the mesh
    disp_applied = apply_heightmap_displace(
        plane,
        pack.height_path,
        strength=0.06,
        mid_level=0.5,
        subdiv_levels=2,
        apply_modifiers=True,
        bpy_mod=bpy,
    )
    assert disp_applied["applied"] is True
    assert len(plane.data.vertices) > 64


def test_cli_forge_pbr_and_mcp_forge_pbr_e2e(tmp_path: Path):
    src_png = write_png_rgba(tmp_path / "cli_src.png", _make_leaf_on_light_bg(64))

    # 1. CLI forge-pbr --mode both
    cli_out = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "forge-pbr",
            "--image",
            str(src_png),
            "--out-dir",
            str(cli_out),
            "--mode",
            "both",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"CLI forge-pbr failed: {proc.stderr}\n{proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert Path(payload["pbr_pack"]["normal_path"]).is_file()
    assert Path(payload["alpha_cutout"]["output_path"]).is_file()

    # 2. MCP server subprocess calling omniforge_forge_pbr
    mcp_out = tmp_path / "mcp_out"
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "omniforge_forge_pbr",
                "arguments": {
                    "image_path": str(src_png),
                    "output_dir": str(mcp_out),
                    "mode": "both",
                },
            },
        },
    ]
    mcp_proc = subprocess.run(
        [sys.executable, "-m", "omniforge_core.mcp_server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert mcp_proc.returncode == 0, f"MCP server failed: {mcp_proc.stderr}"
    lines = [json.loads(line) for line in mcp_proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 3
    tool_names = [t["name"] for t in lines[1]["result"]["tools"]]
    assert "omniforge_forge_pbr" in tool_names

    call_res = lines[2]["result"]
    assert call_res["isError"] is False
    tool_body = json.loads(call_res["content"][0]["text"])
    assert tool_body["ok"] is True
    assert Path(tool_body["pbr_pack"]["albedo_path"]).is_file()
    assert Path(tool_body["alpha_cutout"]["output_path"]).is_file()


def test_normal_map_opengl_plus_y_on_gaussian_bump(tmp_path: Path):
    """Convex 2D Gaussian bump must yield OpenGL +Y tangent-space normals."""
    size = 129
    cy = cx = size // 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    sigma = 18.0
    bump = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    rgba = np.stack([bump, bump, bump, np.ones_like(bump)], axis=-1)
    src_png = write_png_rgba(tmp_path / "gaussian_bump.png", rgba)

    pack = synthesize_pbr_pack(src_png, tmp_path / "bump_out", make_tileable=False, normal_strength=10.0)
    nmap = read_png_rgba(pack.normal_path)[:, :, :3]

    offset = 12
    top_g = float(nmap[cy - offset, cx, 1])
    bot_g = float(nmap[cy + offset, cx, 1])
    left_r = float(nmap[cy, cx - offset, 0])
    right_r = float(nmap[cy, cx + offset, 0])
    peak = nmap[cy, cx]

    assert top_g > 0.55, f"Top slope (+Y) G={top_g:.4f} <= 0.55"
    assert bot_g < 0.45, f"Bottom slope (-Y) G={bot_g:.4f} >= 0.45"
    assert left_r < 0.45, f"Left slope (-X) R={left_r:.4f} >= 0.45"
    assert right_r > 0.55, f"Right slope (+X) R={right_r:.4f} <= 0.55"
    assert np.allclose(peak, [0.5, 0.5, 1.0], atol=0.02), f"Peak normal={peak}"

    # Verify all vectors have unit length within [0.98, 1.02]
    vec = nmap * 2.0 - 1.0
    lengths = np.linalg.norm(vec, axis=-1)
    assert float(np.min(lengths)) >= 0.98 and float(np.max(lengths)) <= 1.02, (
        f"Normal lengths out of [0.98, 1.02]: min={float(np.min(lengths)):.4f}, max={float(np.max(lengths)):.4f}"
    )
    print(f"[NORMAL_METRIC] top_G={top_g:.4f}, bot_G={bot_g:.4f}, left_R={left_r:.4f}, right_R={right_r:.4f}, peak={peak.round(4).tolist()}")


def test_extract_alpha_cutout_despill_reduces_halo_by_70_percent(tmp_path: Path):
    """Edge despill must reduce mean RGB distance to true foreground on semi-transparent edge pixels by >=70%."""
    size = 96
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt((xx - size * 0.5) ** 2 + (yy - size * 0.5) ** 2)

    fg_rgb = np.array([0.10, 0.62, 0.16], dtype=np.float32)
    bg_rgb = np.array([1.00, 1.00, 1.00], dtype=np.float32)

    # Smooth anti-aliased disc coverage over a 5px transition band
    cov = np.clip((26.0 - dist) / 5.0, 0.0, 1.0).astype(np.float32)
    rgb = cov[:, :, None] * fg_rgb[None, None, :] + (1.0 - cov[:, :, None]) * bg_rgb[None, None, :]
    rgba = np.concatenate([rgb, np.ones((size, size, 1), dtype=np.float32)], axis=-1)
    src_png = write_png_rgba(tmp_path / "aa_disc.png", rgba)

    out_no = tmp_path / "cut_no_despill.png"
    out_yes = tmp_path / "cut_despill.png"
    extract_alpha_cutout(src_png, out_no, bg_color=(1.0, 1.0, 1.0), threshold=0.45, feather=0.35, despill=False)
    extract_alpha_cutout(src_png, out_yes, bg_color=(1.0, 1.0, 1.0), threshold=0.45, feather=0.35, despill=True)

    arr_no = read_png_rgba(out_no)
    arr_yes = read_png_rgba(out_yes)
    edge_mask = (arr_yes[:, :, 3] > 0.05) & (arr_yes[:, :, 3] < 0.95)
    assert int(np.sum(edge_mask)) > 50

    dist_no = float(np.mean(np.linalg.norm(arr_no[edge_mask, :3] - fg_rgb[None, :], axis=-1)))
    dist_yes = float(np.mean(np.linalg.norm(arr_yes[edge_mask, :3] - fg_rgb[None, :], axis=-1)))
    reduction = (dist_no - dist_yes) / max(dist_no, 1e-6)
    print(f"[DESPILL_METRIC] edge_px={int(np.sum(edge_mask))}, dist_no={dist_no:.4f}, dist_yes={dist_yes:.4f}, reduction={reduction * 100:.2f}%")
    assert reduction >= 0.70, f"Despill halo reduction {reduction * 100:.2f}% < 70%"


def test_extract_alpha_cutout_despill_strict_defaults_1_5px_and_4px_aa(tmp_path: Path):
    """Strictly on default threshold=0.14, feather=0.05, despill must cut halo by >=75% for both 1.5px and 4px AA."""
    size = 128
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt((xx - size * 0.5) ** 2 + (yy - size * 0.5) ** 2)

    fg_rgb = np.array([0.10, 0.62, 0.16], dtype=np.float32)
    bg_rgb = np.array([1.00, 1.00, 1.00], dtype=np.float32)

    for aa_width in (1.5, 4.0):
        cov = np.clip((38.0 - dist) / aa_width, 0.0, 1.0).astype(np.float32)
        rgb = cov[:, :, None] * fg_rgb[None, None, :] + (1.0 - cov[:, :, None]) * bg_rgb[None, None, :]
        rgba = np.concatenate([rgb, np.ones((size, size, 1), dtype=np.float32)], axis=-1)
        src_png = write_png_rgba(tmp_path / f"aa_{aa_width}.png", rgba)

        out_no = tmp_path / f"cut_no_{aa_width}.png"
        out_yes = tmp_path / f"cut_yes_{aa_width}.png"

        # Strictly default threshold=0.14 and feather=0.05
        extract_alpha_cutout(src_png, out_no, bg_color=(1.0, 1.0, 1.0), despill=False)
        extract_alpha_cutout(src_png, out_yes, bg_color=(1.0, 1.0, 1.0), despill=True)

        arr_no = read_png_rgba(out_no)
        arr_yes = read_png_rgba(out_yes)
        alpha = arr_yes[:, :, 3]

        band_all = (alpha > 0.05) & (alpha < 0.95)
        band_hi = (alpha >= 0.50) & (alpha < 0.95)
        assert int(np.sum(band_all)) > 10, f"Too few edge pixels for aa={aa_width}"
        assert int(np.sum(band_hi)) > 5, f"Too few high-alpha edge pixels for aa={aa_width}"

        dist_all_no = float(np.mean(np.linalg.norm(arr_no[band_all, :3] - fg_rgb[None, :], axis=-1)))
        dist_all_yes = float(np.mean(np.linalg.norm(arr_yes[band_all, :3] - fg_rgb[None, :], axis=-1)))
        red_all = (dist_all_no - dist_all_yes) / max(dist_all_no, 1e-6)

        dist_hi_no = float(np.mean(np.linalg.norm(arr_no[band_hi, :3] - fg_rgb[None, :], axis=-1)))
        dist_hi_yes = float(np.mean(np.linalg.norm(arr_yes[band_hi, :3] - fg_rgb[None, :], axis=-1)))
        red_hi = (dist_hi_no - dist_hi_yes) / max(dist_hi_no, 1e-6)

        center_mask = (alpha == 1.0) & (cov == 1.0)
        assert int(np.sum(center_mask)) > 100
        center_diff = float(np.mean(np.abs(arr_yes[center_mask, :3] - arr_no[center_mask, :3])))

        print(
            f"[DESPILL_DEFAULT] aa={aa_width}px "
            f"all_px={int(np.sum(band_all))} red_all={red_all * 100:.2f}% "
            f"hi_px={int(np.sum(band_hi))} red_hi={red_hi * 100:.2f}% "
            f"center_diff={center_diff:.6f}"
        )
        assert red_all >= 0.75, f"aa={aa_width}px: 0.05<alpha<0.95 reduction {red_all * 100:.2f}% < 75%"
        assert red_hi >= 0.75, f"aa={aa_width}px: 0.50<=alpha<0.95 reduction {red_hi * 100:.2f}% < 75%"
        assert center_diff < 0.01, f"aa={aa_width}px: pure center distorted (mean_abs_diff={center_diff:.6f})"
