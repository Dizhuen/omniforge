"""Kernel-controlled render_inspect: cameras, framing, clay_4view, macro_crops, eye_level/street_showcase, role hiding, and File Output muting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..compat.compat_53 import (
    configure_render_engine,
    detect_cycles_compute_device,
    muted_file_output_nodes,
    purge_orphans,
)
from .checks import compute_object_world_aabb
from .contact_sheet import build_contact_sheet

INSPECT_MODES = frozenset(
    {
        "orbit_4view",
        "top_down",
        "hero_shot",
        "eye_level",
        "street_showcase",
        "clay_4view",
        "macro_crops",
    }
)


@dataclass(frozen=True)
class RenderInspectResult:
    mode: str
    engine: str
    image_paths: tuple[Path, ...]
    muted_output_nodes: int
    hidden_helper_objects: int
    contact_sheet_path: Path | None = None
    added_fallback_light: bool = False
    clay_override: bool = False


VALID_DEVICE_PREFERENCES = frozenset({"AUTO", "CPU", "GPU"})


@dataclass(frozen=True)
class FinalRenderProfile:
    """Production render profile applied to a scene before saving the final .blend."""

    engine: str = "CYCLES"
    resolution: tuple[int, int] = (1024, 680)
    samples: int = 64
    use_denoising: bool = True
    denoising_input_passes: str = "RGB_ALBEDO_NORMAL"
    use_adaptive_sampling: bool = True
    view_transform: str = "AgX"
    look: str = "AgX - Medium High Contrast"
    exposure: float = 0.0
    device_preference: str = "AUTO"


def apply_final_render_profile(scene, profile: FinalRenderProfile, bpy_mod=None) -> dict[str, object]:
    """Apply FinalRenderProfile settings cleanly onto a Blender 5.3.1 scene.

    Honors ``profile.device_preference`` (``"AUTO" | "CPU" | "GPU"``), selecting GPU
    when a supported Cycles GPU backend is available and safely falling back to CPU
    on headless/CPU-only VMs.
    """
    pref = str(profile.device_preference).upper()
    if pref not in VALID_DEVICE_PREFERENCES:
        raise ValueError(
            f"Unsupported device_preference {profile.device_preference!r}; "
            f"expected one of {sorted(VALID_DEVICE_PREFERENCES)}"
        )

    if pref == "CPU":
        device_info = {"device": "CPU", "compute_device_type": "NONE", "devices": []}
        force_cpu = True
    else:
        device_info = detect_cycles_compute_device(bpy_mod=bpy_mod, activate=True)
        force_cpu = device_info["device"] != "GPU"

    configure_render_engine(
        scene,
        engine=profile.engine,
        samples=profile.samples,
        use_denoising=profile.use_denoising,
        force_cpu=force_cpu,
        resolution_x=profile.resolution[0],
        resolution_y=profile.resolution[1],
    )
    if profile.engine == "CYCLES" and hasattr(scene, "cycles"):
        if hasattr(scene.cycles, "use_adaptive_sampling"):
            scene.cycles.use_adaptive_sampling = bool(profile.use_adaptive_sampling)
        if hasattr(scene.cycles, "denoising_input_passes"):
            scene.cycles.denoising_input_passes = str(profile.denoising_input_passes)
    if hasattr(scene, "view_settings"):
        scene.view_settings.view_transform = str(profile.view_transform)
        scene.view_settings.look = str(profile.look)
        scene.view_settings.exposure = float(profile.exposure)
    return device_info


@dataclass(frozen=True)
class _SceneBounds:
    center: tuple[float, float, float]
    radius: float
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]
    ground_z: float
    struct_center: tuple[float, float, float]
    struct_radius: float
    struct_min_xyz: tuple[float, float, float]
    struct_max_xyz: tuple[float, float, float]


def _scene_has_visible_lighting(scene) -> bool:
    """Return True if the scene already has a visible LIGHT (energy > 0) or active World Sky/Background."""
    for obj in scene.objects:
        if obj.type != "LIGHT":
            continue
        if bool(getattr(obj, "hide_render", False)):
            continue
        if obj.data is not None and float(getattr(obj.data, "energy", 0.0)) > 0.0:
            return True

    world = getattr(scene, "world", None)
    if world is not None:
        nt = getattr(world, "node_tree", None)
        if nt is not None:
            for node in nt.nodes:
                if node.bl_idname == "ShaderNodeTexSky":
                    return True
                if node.bl_idname == "ShaderNodeBackground":
                    strength_inp = node.inputs.get("Strength")
                    strength = float(strength_inp.default_value) if strength_inp is not None else 0.0
                    if strength > 0.0:
                        return True
        else:
            col = getattr(world, "color", None)
            if col is not None and max(float(c) for c in col) > 0.0:
                return True

    return False


def _compute_scene_bounds_detailed(objects: Iterable, default_ground_z: float = 0.0) -> _SceneBounds:
    from mathutils import Vector  # type: ignore

    min_v = Vector((math.inf, math.inf, math.inf))
    max_v = Vector((-math.inf, -math.inf, -math.inf))
    s_min_v = Vector((math.inf, math.inf, math.inf))
    s_max_v = Vector((-math.inf, -math.inf, -math.inf))
    found = False
    found_struct = False
    ground_top_zs: list[float] = []

    for obj in objects:
        if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
            continue
        aabb = compute_object_world_aabb(obj)
        if aabb is None:
            continue
        found = True
        omin, omax = aabb
        is_ground = bool(obj.get("forge_ground", False))
        if is_ground:
            ground_top_zs.append(float(omax[2]))
        else:
            found_struct = True
            s_min_v.x = min(s_min_v.x, omin[0])
            s_min_v.y = min(s_min_v.y, omin[1])
            s_min_v.z = min(s_min_v.z, omin[2])
            s_max_v.x = max(s_max_v.x, omax[0])
            s_max_v.y = max(s_max_v.y, omax[1])
            s_max_v.z = max(s_max_v.z, omax[2])

        min_v.x = min(min_v.x, omin[0])
        min_v.y = min(min_v.y, omin[1])
        min_v.z = min(min_v.z, omin[2])
        max_v.x = max(max_v.x, omax[0])
        max_v.y = max(max_v.y, omax[1])
        max_v.z = max(max_v.z, omax[2])

    if not found:
        return _SceneBounds(
            center=(0.0, 0.0, 0.0),
            radius=2.0,
            min_xyz=(-1.0, -1.0, -1.0),
            max_xyz=(1.0, 1.0, 1.0),
            ground_z=default_ground_z,
            struct_center=(0.0, 0.0, 0.0),
            struct_radius=2.0,
            struct_min_xyz=(-1.0, -1.0, -1.0),
            struct_max_xyz=(1.0, 1.0, 1.0),
        )

    center = (min_v + max_v) * 0.5
    radius = max((max_v - min_v).length * 0.5, 0.5)
    gz = min(ground_top_zs) if ground_top_zs else default_ground_z

    if found_struct:
        s_center = (s_min_v + s_max_v) * 0.5
        s_radius = max((s_max_v - s_min_v).length * 0.5, 0.5)
        s_min_xyz = (float(s_min_v.x), float(s_min_v.y), float(s_min_v.z))
        s_max_xyz = (float(s_max_v.x), float(s_max_v.y), float(s_max_v.z))
    else:
        s_center = center
        s_radius = radius
        s_min_xyz = (float(min_v.x), float(min_v.y), float(min_v.z))
        s_max_xyz = (float(max_v.x), float(max_v.y), float(max_v.z))

    return _SceneBounds(
        center=(float(center.x), float(center.y), float(center.z)),
        radius=float(radius),
        min_xyz=(float(min_v.x), float(min_v.y), float(min_v.z)),
        max_xyz=(float(max_v.x), float(max_v.y), float(max_v.z)),
        ground_z=gz,
        struct_center=(float(s_center.x), float(s_center.y), float(s_center.z)),
        struct_radius=float(s_radius),
        struct_min_xyz=s_min_xyz,
        struct_max_xyz=s_max_xyz,
    )


def _compute_scene_bounds(objects: Iterable) -> tuple[tuple[float, float, float], float]:
    b = _compute_scene_bounds_detailed(objects)
    return b.center, b.radius


def _look_at(cam_obj, target_xyz: tuple[float, float, float]) -> None:
    from mathutils import Vector  # type: ignore

    direction = Vector(target_xyz) - cam_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def _eye_level_view(bounds: _SceneBounds) -> tuple[str, tuple[float, float, float], tuple[float, float, float], float]:
    """Frame pedestrian eye-level view strictly from structure bounds (ignoring large ground plane edges)."""
    scx, scy, scz = bounds.struct_center
    s_min_x, s_min_y, _ = bounds.struct_min_xyz
    s_max_x, s_max_y, s_max_z = bounds.struct_max_xyz
    span_x = max(s_max_x - s_min_x, 2.0)
    span_y = max(s_max_y - s_min_y, 2.0)

    eye_z = bounds.ground_z + 1.7
    cam_x = scx - min(span_x * 0.08, 1.5)
    cam_y = s_min_y - max(min(span_y * 0.18, 5.0), 2.5)
    target_z = max(eye_z + 0.3, min(scz, bounds.ground_z + max(2.6, (s_max_z - bounds.ground_z) * 0.40)))
    return ("eye_level", (cam_x, cam_y, eye_z), (scx, scy, target_z), 35.0)


def _build_clay_override_material(bpy_mod, ao_distance: float = 0.5):
    """Create temporary neutral grey clay material with soft Ambient Occlusion crevice shading (no use_nodes=True)."""
    mat = bpy_mod.data.materials.new(name="__omniforge_clay_mat")
    mat.diffuse_color = (0.48, 0.48, 0.48, 1.0)
    nt = mat.node_tree
    if nt is not None:
        nodes = nt.nodes
        links = nt.links
        bsdf = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        output = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
        if bsdf is None:
            bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        if output is None:
            output = nodes.new("ShaderNodeOutputMaterial")
        if not output.inputs["Surface"].is_linked:
            links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

        bsdf.inputs["Base Color"].default_value = (0.48, 0.48, 0.48, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.62

        ao = nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Color"].default_value = (0.48, 0.48, 0.48, 1.0)
        ao.inputs["Distance"].default_value = max(0.15, float(ao_distance))

        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.35
        mix.inputs["A"].default_value = (0.48, 0.48, 0.48, 1.0)
        links.new(ao.outputs["Color"], mix.inputs["B"])
        links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    return mat


def _compute_macro_views(
    objs_scope: Sequence[object],
    bounds: _SceneBounds,
    *,
    focus_objects: Sequence[str] | None = None,
    focus_points: Sequence[tuple[float, float, float]] | None = None,
) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float], float]]:
    """Build 4 tight macro-crop camera views (65-85mm lens, 1.6-2.2x local_radius) on critical zones."""
    from mathutils import Vector  # type: ignore

    azimuths_deg = (35.0, 125.0, 215.0, 305.0)
    elev_factors = (0.28, 0.48, 0.38, 0.52)
    lens_mm = 75.0  # within 65-85mm macro range

    targets: list[tuple[str, tuple[float, float, float], float]] = []

    if focus_points:
        local_r = max(0.25, bounds.struct_radius * 0.35)
        for idx, pt in enumerate(focus_points):
            targets.append((f"macro_{idx + 1}", (float(pt[0]), float(pt[1]), float(pt[2])), local_r))
    elif focus_objects:
        by_name = {getattr(o, "name", ""): o for o in objs_scope}
        for idx, name in enumerate(focus_objects):
            obj = by_name.get(str(name))
            if obj is None:
                continue
            aabb = compute_object_world_aabb(obj)
            if aabb is None:
                continue
            omin, omax = aabb
            center = (
                0.5 * (omin[0] + omax[0]),
                0.5 * (omin[1] + omax[1]),
                0.5 * (omin[2] + omax[2]),
            )
            lrad = max((Vector(omax) - Vector(omin)).length * 0.5, 0.2)
            safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in str(name))[:20]
            targets.append((f"macro_{idx + 1}_{safe_name}", center, lrad))

    if not targets:
        # Automatically pick 4 critical geometric zones from scene objects
        candidates: list[tuple[object, tuple[float, float, float], tuple[float, float, float], float, int]] = []
        for obj in objs_scope:
            if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
                continue
            if bool(obj.get("forge_ground", False)):
                continue
            aabb = compute_object_world_aabb(obj)
            if aabb is None:
                continue
            omin, omax = aabb
            lrad = max((Vector(omax) - Vector(omin)).length * 0.5, 0.2)
            polys = len(obj.data.polygons) if getattr(obj, "type", None) == "MESH" and obj.data is not None else 0
            candidates.append((obj, omin, omax, lrad, polys))

        if candidates:
            # 1) Ground contact / lowest min_z zone
            lowest = min(candidates, key=lambda c: c[1][2])
            low_pt = (0.5 * (lowest[1][0] + lowest[2][0]), 0.5 * (lowest[1][1] + lowest[2][1]), lowest[1][2])
            targets.append(("macro_1_ground_contact", low_pt, max(lowest[3] * 0.65, 0.2)))

            # 2) Top silhouette / highest max_z zone
            highest = max(candidates, key=lambda c: c[2][2])
            high_pt = (0.5 * (highest[1][0] + highest[2][0]), 0.5 * (highest[1][1] + highest[2][1]), highest[2][2])
            targets.append(("macro_2_top_silhouette", high_pt, max(highest[3] * 0.65, 0.2)))

            # 3) Most polygon-dense object center
            by_polys = sorted(candidates, key=lambda c: (c[4], c[3]), reverse=True)
            dense = by_polys[0]
            dense_pt = (
                0.5 * (dense[1][0] + dense[2][0]),
                0.5 * (dense[1][1] + dense[2][1]),
                0.5 * (dense[1][2] + dense[2][2]),
            )
            targets.append(("macro_3_dense_detail", dense_pt, max(dense[3] * 0.75, 0.2)))

            # 4) Second-most complex object or structural corner junction
            if len(by_polys) >= 2:
                second = by_polys[1]
                sec_pt = (
                    0.5 * (second[1][0] + second[2][0]),
                    0.5 * (second[1][1] + second[2][1]),
                    0.5 * (second[1][2] + second[2][2]),
                )
                targets.append(("macro_4_secondary_detail", sec_pt, max(second[3] * 0.75, 0.2)))
            else:
                smin, smax = bounds.struct_min_xyz, bounds.struct_max_xyz
                corner_pt = (smax[0], smin[1], 0.5 * (smin[2] + smax[2]))
                targets.append(("macro_4_corner_joint", corner_pt, max(bounds.struct_radius * 0.55, 0.2)))
        else:
            cx, cy, cz = bounds.center
            r = max(bounds.radius * 0.5, 0.25)
            targets = [
                ("macro_1_ground_contact", (cx, cy, bounds.min_xyz[2]), r),
                ("macro_2_top_silhouette", (cx, cy, bounds.max_xyz[2]), r),
                ("macro_3_dense_detail", (cx, cy, cz), r),
                ("macro_4_corner_joint", (bounds.max_xyz[0], bounds.min_xyz[1], cz), r),
            ]

    views: list[tuple[str, tuple[float, float, float], tuple[float, float, float], float]] = []
    for idx, (vname, target_pt, local_rad) in enumerate(targets):
        az = math.radians(azimuths_deg[idx % len(azimuths_deg)])
        ef = elev_factors[idx % len(elev_factors)]
        # Camera distance strictly within 1.6-2.2 x local_radius
        dist = max(local_rad * 1.9, 0.35)
        cam_pos = (
            target_pt[0] + dist * math.cos(az),
            target_pt[1] + dist * math.sin(az),
            target_pt[2] + dist * ef,
        )
        views.append((vname, cam_pos, target_pt, lens_mm))
    return views


def _camera_views(
    mode: str,
    bounds: _SceneBounds,
    *,
    objs_scope: Sequence[object] = (),
    focus_objects: Sequence[str] | None = None,
    focus_points: Sequence[tuple[float, float, float]] | None = None,
) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float], float]]:
    """Return list of (view_name, cam_pos, target_xyz, lens_mm)."""
    cx, cy, cz = bounds.center
    dist = bounds.radius * 2.6

    if mode == "hero_shot":
        ang = math.radians(38.0)
        return [
            ("hero", (cx + dist * math.cos(ang), cy - dist * math.sin(ang), cz + dist * 0.55), bounds.center, 45.0),
        ]
    if mode == "top_down":
        return [
            ("top_down", (cx, cy - 0.01, cz + dist * 1.45), bounds.center, 45.0),
        ]
    if mode == "eye_level":
        return [_eye_level_view(bounds)]
    if mode in ("orbit_4view", "clay_4view"):
        views = []
        for idx, deg in enumerate((35.0, 125.0, 215.0, 305.0)):
            rad = math.radians(deg)
            views.append(
                (
                    f"orbit_{idx + 1}",
                    (cx + dist * math.cos(rad), cy + dist * math.sin(rad), cz + dist * 0.5),
                    bounds.center,
                    45.0,
                )
            )
        return views
    if mode == "macro_crops":
        return _compute_macro_views(
            objs_scope,
            bounds,
            focus_objects=focus_objects,
            focus_points=focus_points,
        )
    if mode == "street_showcase":
        rad1 = math.radians(35.0)
        rad2 = math.radians(215.0)
        return [
            ("top_down", (cx, cy - 0.01, cz + dist * 1.45), bounds.center, 45.0),
            _eye_level_view(bounds),
            ("orbit_1", (cx + dist * math.cos(rad1), cy + dist * math.sin(rad1), cz + dist * 0.5), bounds.center, 45.0),
            ("orbit_2", (cx + dist * math.cos(rad2), cy + dist * math.sin(rad2), cz + dist * 0.5), bounds.center, 45.0),
        ]
    raise ValueError(f"Unsupported render_inspect mode {mode!r}; expected one of {sorted(INSPECT_MODES)}")


def _normalize_modes(mode: str | Sequence[str]) -> list[str]:
    if isinstance(mode, str):
        modes = [mode]
    else:
        modes = [str(m) for m in mode]
    if not modes:
        raise ValueError("render_inspect requires at least one mode")
    for m in modes:
        if m not in INSPECT_MODES:
            raise ValueError(f"Unsupported render_inspect mode: {m!r}; expected one of {sorted(INSPECT_MODES)}")
    return modes


def render_inspect(
    output_dir: str | Path,
    *,
    mode: str | Sequence[str] = "hero_shot",
    engine: str = "BLENDER_WORKBENCH",
    resolution: tuple[int, int] = (384, 384),
    samples: int = 16,
    use_denoising: bool = False,
    target_collection=None,
    ground_z: float = 0.0,
    save_contact_sheet: bool = False,
    add_fallback_light: bool | None = None,
    clay_override: bool = False,
    focus_objects: Sequence[str] | None = None,
    focus_points: Sequence[tuple[float, float, float]] | None = None,
    bpy_mod=None,
) -> RenderInspectResult:
    """Render kernel-controlled inspection views of the active scene or collection."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    modes = _normalize_modes(mode)
    mode_label = "+".join(modes)
    uses_clay = bool(clay_override) or ("clay_4view" in modes)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy_mod.context.scene

    prev_engine = scene.render.engine
    prev_cam = scene.camera
    prev_filepath = scene.render.filepath
    prev_res = (scene.render.resolution_x, scene.render.resolution_y)
    prev_res_pct = int(scene.render.resolution_percentage)
    prev_use_compositing = bool(scene.render.use_compositing)
    view_layer = scene.view_layers[0] if len(scene.view_layers) > 0 else None
    prev_material_override = view_layer.material_override if view_layer is not None else None
    has_cycles = hasattr(scene, "cycles")
    prev_cycles_device = getattr(scene.cycles, "device", None) if has_cycles else None
    prev_cycles_samples = int(getattr(scene.cycles, "samples", 16)) if has_cycles else None
    prev_cycles_denoise = (
        bool(getattr(scene.cycles, "use_denoising", False))
        if has_cycles and hasattr(scene.cycles, "use_denoising")
        else None
    )
    prev_cycles_adaptive = (
        bool(getattr(scene.cycles, "use_adaptive_sampling", True))
        if has_cycles and hasattr(scene.cycles, "use_adaptive_sampling")
        else None
    )
    prev_cycles_denoise_passes = (
        str(getattr(scene.cycles, "denoising_input_passes", "RGB_ALBEDO_NORMAL"))
        if has_cycles and hasattr(scene.cycles, "denoising_input_passes")
        else None
    )
    has_wb_shading = hasattr(scene, "display") and hasattr(scene.display, "shading")
    wb_shading = scene.display.shading if has_wb_shading else None
    prev_wb_light = str(getattr(wb_shading, "light", "STUDIO")) if wb_shading is not None else None
    prev_wb_color_type = str(getattr(wb_shading, "color_type", "MATERIAL")) if wb_shading is not None else None
    prev_wb_single_color = (
        tuple(float(c) for c in wb_shading.single_color)
        if wb_shading is not None and hasattr(wb_shading, "single_color")
        else None
    )
    prev_wb_show_cavity = (
        bool(getattr(wb_shading, "show_cavity", False))
        if wb_shading is not None and hasattr(wb_shading, "show_cavity")
        else None
    )

    objs_scope = list(target_collection.all_objects) if target_collection is not None else list(scene.objects)
    bounds = _compute_scene_bounds_detailed(objs_scope, default_ground_z=ground_z)

    hidden_prev: list[tuple[object, bool]] = []
    for obj in scene.objects:
        if obj.get("forge_role") in ("collision_proxy", "helper"):
            hidden_prev.append((obj, bool(obj.hide_render)))
            obj.hide_render = True

    cam_data = bpy_mod.data.cameras.new("__omniforge_inspect_cam")
    cam_data.lens = 45.0
    cam_data.clip_end = max(1000.0, bounds.radius * 20.0)
    cam_obj = bpy_mod.data.objects.new("__omniforge_inspect_cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    need_fallback_light = (
        bool(add_fallback_light)
        if add_fallback_light is not None
        else (not _scene_has_visible_lighting(scene))
    )
    light_data = None
    light_obj = None
    if need_fallback_light and not uses_clay:
        light_data = bpy_mod.data.lights.new("__omniforge_inspect_sun", type="SUN")
        light_data.energy = 3.0
        light_obj = bpy_mod.data.objects.new("__omniforge_inspect_sun", light_data)
        light_obj.rotation_euler = (math.radians(45.0), math.radians(15.0), math.radians(35.0))
        scene.collection.objects.link(light_obj)

    clay_mat = None
    clay_lights: list[tuple[object, object]] = []
    if uses_clay:
        clay_mat = _build_clay_override_material(bpy_mod, ao_distance=max(0.25, bounds.radius * 0.25))
        # Studio side key + subtle rim light for high-contrast silhouette/bevel inspection
        key_data = bpy_mod.data.lights.new("__omniforge_clay_key", type="SUN")
        key_data.energy = 4.2
        key_obj = bpy_mod.data.objects.new("__omniforge_clay_key", key_data)
        key_obj.rotation_euler = (math.radians(52.0), math.radians(18.0), math.radians(55.0))
        scene.collection.objects.link(key_obj)
        clay_lights.append((key_obj, key_data))

        rim_data = bpy_mod.data.lights.new("__omniforge_clay_rim", type="SUN")
        rim_data.energy = 1.4
        rim_obj = bpy_mod.data.objects.new("__omniforge_clay_rim", rim_data)
        rim_obj.rotation_euler = (math.radians(30.0), math.radians(-12.0), math.radians(225.0))
        scene.collection.objects.link(rim_obj)
        clay_lights.append((rim_obj, rim_data))

    rendered_paths: list[Path] = []
    muted_count = 0

    try:
        configure_render_engine(
            scene,
            engine=engine,
            samples=samples,
            use_denoising=use_denoising,
            force_cpu=True,
            resolution_x=resolution[0],
            resolution_y=resolution[1],
        )

        scene.render.use_compositing = False
        with muted_file_output_nodes(scene, bpy_mod=bpy_mod) as muted_nodes:
            muted_count = len(muted_nodes)
            for m in modes:
                is_clay_mode = bool(clay_override) or (m == "clay_4view")
                if view_layer is not None:
                    view_layer.material_override = clay_mat if is_clay_mode else prev_material_override
                if wb_shading is not None and engine == "BLENDER_WORKBENCH":
                    if is_clay_mode:
                        wb_shading.light = "STUDIO"
                        wb_shading.color_type = "SINGLE"
                        if hasattr(wb_shading, "single_color"):
                            wb_shading.single_color = (0.48, 0.48, 0.48)
                        if hasattr(wb_shading, "show_cavity"):
                            wb_shading.show_cavity = True
                    else:
                        if prev_wb_light is not None:
                            wb_shading.light = prev_wb_light
                        if prev_wb_color_type is not None:
                            wb_shading.color_type = prev_wb_color_type
                        if prev_wb_single_color is not None and hasattr(wb_shading, "single_color"):
                            wb_shading.single_color = prev_wb_single_color
                        if prev_wb_show_cavity is not None and hasattr(wb_shading, "show_cavity"):
                            wb_shading.show_cavity = prev_wb_show_cavity

                for view_name, cam_pos, target_xyz, lens_mm in _camera_views(
                    m,
                    bounds,
                    objs_scope=objs_scope,
                    focus_objects=focus_objects,
                    focus_points=focus_points,
                ):
                    cam_data.lens = lens_mm
                    cam_obj.location = cam_pos
                    _look_at(cam_obj, target_xyz)
                    img_path = out_dir / f"inspect_{m}_{view_name}.png"
                    scene.render.filepath = str(img_path)
                    bpy_mod.ops.render.render(write_still=True)
                    rendered_paths.append(img_path)
    finally:
        if wb_shading is not None:
            if prev_wb_light is not None:
                wb_shading.light = prev_wb_light
            if prev_wb_color_type is not None:
                wb_shading.color_type = prev_wb_color_type
            if prev_wb_single_color is not None and hasattr(wb_shading, "single_color"):
                wb_shading.single_color = prev_wb_single_color
            if prev_wb_show_cavity is not None and hasattr(wb_shading, "show_cavity"):
                wb_shading.show_cavity = prev_wb_show_cavity
        if view_layer is not None:
            view_layer.material_override = prev_material_override
        scene.camera = prev_cam
        scene.render.engine = prev_engine
        scene.render.filepath = prev_filepath
        scene.render.resolution_x, scene.render.resolution_y = prev_res
        scene.render.resolution_percentage = prev_res_pct
        scene.render.use_compositing = prev_use_compositing
        if has_cycles:
            if prev_cycles_device is not None:
                scene.cycles.device = prev_cycles_device
            if prev_cycles_samples is not None:
                scene.cycles.samples = prev_cycles_samples
            if prev_cycles_denoise is not None and hasattr(scene.cycles, "use_denoising"):
                scene.cycles.use_denoising = prev_cycles_denoise
            if prev_cycles_adaptive is not None and hasattr(scene.cycles, "use_adaptive_sampling"):
                scene.cycles.use_adaptive_sampling = prev_cycles_adaptive
            if prev_cycles_denoise_passes is not None and hasattr(scene.cycles, "denoising_input_passes"):
                scene.cycles.denoising_input_passes = prev_cycles_denoise_passes

        for obj, was_hidden in hidden_prev:
            obj.hide_render = was_hidden

        bpy_mod.data.objects.remove(cam_obj, do_unlink=True)
        bpy_mod.data.cameras.remove(cam_data)
        if light_obj is not None:
            bpy_mod.data.objects.remove(light_obj, do_unlink=True)
        if light_data is not None:
            bpy_mod.data.lights.remove(light_data)
        for l_obj, l_data in clay_lights:
            bpy_mod.data.objects.remove(l_obj, do_unlink=True)
            bpy_mod.data.lights.remove(l_data)
        if clay_mat is not None:
            bpy_mod.data.materials.remove(clay_mat)
        purge_orphans(bpy_mod=bpy_mod)

    contact_sheet_path: Path | None = None
    if save_contact_sheet and len(rendered_paths) >= 2:
        contact_sheet_path = build_contact_sheet(
            rendered_paths,
            out_dir / f"inspect_{mode_label}_contact_sheet.png",
            cols=2,
            bpy_mod=bpy_mod,
        )

    return RenderInspectResult(
        mode=mode_label,
        engine=engine,
        image_paths=tuple(rendered_paths),
        muted_output_nodes=muted_count,
        hidden_helper_objects=len(hidden_prev),
        contact_sheet_path=contact_sheet_path,
        added_fallback_light=need_fallback_light,
        clay_override=uses_clay,
    )
