"""Kernel-controlled render_inspect: cameras, framing, role hiding, and File Output muting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..compat.compat_53 import (
    configure_render_engine,
    muted_file_output_nodes,
    purge_orphans,
)
from .checks import compute_object_world_aabb

INSPECT_MODES = frozenset({"orbit_4view", "top_down", "hero_shot"})


@dataclass(frozen=True)
class RenderInspectResult:
    mode: str
    engine: str
    image_paths: tuple[Path, ...]
    muted_output_nodes: int
    hidden_helper_objects: int


def _compute_scene_bounds(objects: Iterable) -> tuple[tuple[float, float, float], float]:
    from mathutils import Vector  # type: ignore

    min_v = Vector((math.inf, math.inf, math.inf))
    max_v = Vector((-math.inf, -math.inf, -math.inf))
    found = False

    for obj in objects:
        if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
            continue
        aabb = compute_object_world_aabb(obj)
        if aabb is None:
            continue
        found = True
        omin, omax = aabb
        min_v.x = min(min_v.x, omin[0])
        min_v.y = min(min_v.y, omin[1])
        min_v.z = min(min_v.z, omin[2])
        max_v.x = max(max_v.x, omax[0])
        max_v.y = max(max_v.y, omax[1])
        max_v.z = max(max_v.z, omax[2])

    if not found:
        return (0.0, 0.0, 0.0), 2.0

    center = (min_v + max_v) * 0.5
    radius = max((max_v - min_v).length * 0.5, 0.5)
    return (float(center.x), float(center.y), float(center.z)), float(radius)


def _look_at(cam_obj, target_xyz: tuple[float, float, float]) -> None:
    from mathutils import Vector  # type: ignore

    direction = Vector(target_xyz) - cam_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def _camera_views(
    mode: str,
    center: tuple[float, float, float],
    radius: float,
) -> list[tuple[str, tuple[float, float, float]]]:
    cx, cy, cz = center
    dist = radius * 2.6

    if mode == "hero_shot":
        ang = math.radians(38.0)
        return [
            ("hero", (cx + dist * math.cos(ang), cy - dist * math.sin(ang), cz + dist * 0.55)),
        ]
    if mode == "top_down":
        return [
            ("top_down", (cx, cy - 0.01, cz + dist * 1.45)),
        ]
    if mode == "orbit_4view":
        views = []
        for idx, deg in enumerate((35.0, 125.0, 215.0, 305.0)):
            rad = math.radians(deg)
            views.append(
                (
                    f"orbit_{idx + 1}",
                    (cx + dist * math.cos(rad), cy + dist * math.sin(rad), cz + dist * 0.5),
                )
            )
        return views
    raise ValueError(f"Unsupported render_inspect mode {mode!r}; expected one of {sorted(INSPECT_MODES)}")


def render_inspect(
    output_dir: str | Path,
    *,
    mode: str = "hero_shot",
    engine: str = "BLENDER_WORKBENCH",
    resolution: tuple[int, int] = (384, 384),
    samples: int = 16,
    use_denoising: bool = False,
    target_collection=None,
    bpy_mod=None,
) -> RenderInspectResult:
    """Render kernel-controlled inspection views of the active scene or collection."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if mode not in INSPECT_MODES:
        raise ValueError(f"Unsupported render_inspect mode: {mode!r}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy_mod.context.scene

    prev_engine = scene.render.engine
    prev_cam = scene.camera
    prev_filepath = scene.render.filepath
    prev_res = (scene.render.resolution_x, scene.render.resolution_y)
    prev_use_compositing = bool(scene.render.use_compositing)

    objs_scope = list(target_collection.all_objects) if target_collection is not None else list(scene.objects)
    center, radius = _compute_scene_bounds(objs_scope)

    hidden_prev: list[tuple[object, bool]] = []
    for obj in scene.objects:
        if obj.get("forge_role") in ("collision_proxy", "helper"):
            hidden_prev.append((obj, bool(obj.hide_render)))
            obj.hide_render = True

    cam_data = bpy_mod.data.cameras.new("__omniforge_inspect_cam")
    cam_data.lens = 45.0
    cam_data.clip_end = max(1000.0, radius * 20.0)
    cam_obj = bpy_mod.data.objects.new("__omniforge_inspect_cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    light_data = bpy_mod.data.lights.new("__omniforge_inspect_sun", type="SUN")
    light_data.energy = 3.0
    light_obj = bpy_mod.data.objects.new("__omniforge_inspect_sun", light_data)
    light_obj.rotation_euler = (math.radians(45.0), math.radians(15.0), math.radians(35.0))
    scene.collection.objects.link(light_obj)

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
            for view_name, cam_pos in _camera_views(mode, center, radius):
                cam_obj.location = cam_pos
                _look_at(cam_obj, center)
                img_path = out_dir / f"inspect_{mode}_{view_name}.png"
                scene.render.filepath = str(img_path)
                bpy_mod.ops.render.render(write_still=True)
                rendered_paths.append(img_path)
    finally:
        scene.camera = prev_cam
        scene.render.engine = prev_engine
        scene.render.filepath = prev_filepath
        scene.render.resolution_x, scene.render.resolution_y = prev_res
        scene.render.use_compositing = prev_use_compositing

        for obj, was_hidden in hidden_prev:
            obj.hide_render = was_hidden

        bpy_mod.data.objects.remove(cam_obj, do_unlink=True)
        bpy_mod.data.cameras.remove(cam_data)
        bpy_mod.data.objects.remove(light_obj, do_unlink=True)
        bpy_mod.data.lights.remove(light_data)
        purge_orphans(bpy_mod=bpy_mod)

    return RenderInspectResult(
        mode=mode,
        engine=engine,
        image_paths=tuple(rendered_paths),
        muted_output_nodes=muted_count,
        hidden_helper_objects=len(hidden_prev),
    )
