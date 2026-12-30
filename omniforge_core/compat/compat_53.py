"""Thin compatibility layer for Blender 5.3.1 (bpy==5.3.1).

Every API contract in this module is covered by live unit tests against bpy==5.3.1.
"""

from __future__ import annotations

import contextlib
import os
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

TARGET_BLENDER_VERSION = (5, 3, 1)
MIN_BLENDER_VERSION = (5, 3, 0)

_REGISTERED_CLEANUPS: list[Callable] = []
_CYCLES_GPU_BACKENDS: tuple[str, ...] = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")


class BlenderVersionError(RuntimeError):
    """Raised when the active bpy runtime does not satisfy Blender 5.3+."""


def ensure_blender_53(bpy_mod=None) -> tuple[int, int, int]:
    """Verify that the running Blender/bpy version is >= 5.3.0."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    ver = tuple(int(v) for v in bpy_mod.app.version[:3])
    if ver < MIN_BLENDER_VERSION:
        raise BlenderVersionError(
            f"OmniForge requires Blender >= {MIN_BLENDER_VERSION}, got {ver}"
        )
    return ver


def disable_auto_run_scripts(bpy_mod=None) -> None:
    """Enforce use_scripts=False in preferences for untrusted execution safety."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    prefs = getattr(bpy_mod.context, "preferences", None)
    if prefs is not None and hasattr(prefs, "filepaths"):
        if hasattr(prefs.filepaths, "use_scripts_auto_execute"):
            prefs.filepaths.use_scripts_auto_execute = False


def force_cpu_compositor(scene) -> str:
    """Force scene.render.compositor_device = 'CPU' on headless/CPU VMs."""
    if hasattr(scene.render, "compositor_device"):
        scene.render.compositor_device = "CPU"
        return scene.render.compositor_device
    return "CPU"


def detect_cycles_compute_device(
    bpy_mod=None,
    *,
    activate: bool = True,
) -> dict[str, Any]:
    """Detect the best available Cycles compute device (OPTIX/CUDA/HIP/METAL/ONEAPI) with CPU fallback.

    Returns a dict with keys:
    - ``device``: ``"GPU"`` if a non-CPU Cycles compute device is available, else ``"CPU"``
    - ``compute_device_type``: backend name (e.g. ``"OPTIX"``) or ``"NONE"`` for CPU
    - ``devices``: list of detected device names for the chosen backend
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    prefs = getattr(bpy_mod.context, "preferences", None)
    addons = getattr(prefs, "addons", None) if prefs is not None else None
    cycles_addon = addons.get("cycles") if addons is not None else None
    if cycles_addon is None or not hasattr(cycles_addon, "preferences"):
        return {"device": "CPU", "compute_device_type": "NONE", "devices": []}

    cp = cycles_addon.preferences
    prop = cp.bl_rna.properties.get("compute_device_type")
    supported_enums = {item.identifier for item in prop.enum_items} if prop is not None else set()
    prev_type = str(getattr(cp, "compute_device_type", "NONE"))

    cpu_names: list[str] = []
    for backend in _CYCLES_GPU_BACKENDS:
        if backend not in supported_enums:
            continue
        try:
            cp.compute_device_type = backend
            cp.get_devices()
        except (RuntimeError, TypeError, ValueError):
            continue
        gpu_devs = [d for d in cp.devices if str(getattr(d, "type", "CPU")) != "CPU"]
        if not cpu_names:
            cpu_names = [str(d.name) for d in cp.devices if str(getattr(d, "type", "")) == "CPU"]
        if gpu_devs:
            if activate:
                for d in cp.devices:
                    d.use = str(getattr(d, "type", "CPU")) != "CPU"
            else:
                with contextlib.suppress(RuntimeError, TypeError, ValueError):
                    cp.compute_device_type = prev_type
            return {
                "device": "GPU",
                "compute_device_type": backend,
                "devices": [str(d.name) for d in gpu_devs],
            }

    if activate:
        with contextlib.suppress(RuntimeError, TypeError, ValueError):
            cp.compute_device_type = "NONE"
    else:
        with contextlib.suppress(RuntimeError, TypeError, ValueError):
            cp.compute_device_type = prev_type
    return {"device": "CPU", "compute_device_type": "NONE", "devices": cpu_names}


def configure_render_engine(
    scene,
    engine: str = "BLENDER_WORKBENCH",
    *,
    samples: int = 16,
    use_denoising: bool = True,
    force_cpu: bool = True,
    resolution_x: int = 512,
    resolution_y: int = 512,
) -> str:
    """Configure Blender 5.3.1 render engine for headless inspection or GPU host.

    Supported engines:
    - 'BLENDER_WORKBENCH': fast geometry preview on headless CPU VM
    - 'CYCLES': CPU path-tracing with optional denoise on headless CPU VM
    - 'BLENDER_EEVEE': GPU host preview
    """
    valid_engines = {"BLENDER_WORKBENCH", "CYCLES", "BLENDER_EEVEE"}
    if engine not in valid_engines:
        raise ValueError(f"Unsupported render engine {engine!r}; expected one of {sorted(valid_engines)}")

    scene.render.engine = engine
    scene.render.resolution_x = int(resolution_x)
    scene.render.resolution_y = int(resolution_y)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    if force_cpu:
        force_cpu_compositor(scene)

    if engine == "CYCLES":
        scene.cycles.device = "CPU" if force_cpu else "GPU"
        scene.cycles.samples = int(samples)
        if hasattr(scene.cycles, "use_denoising"):
            scene.cycles.use_denoising = bool(use_denoising)
        if hasattr(scene.cycles, "use_adaptive_sampling"):
            scene.cycles.use_adaptive_sampling = True
    elif engine == "BLENDER_WORKBENCH":
        if hasattr(scene, "display") and hasattr(scene.display, "shading"):
            scene.display.shading.light = "STUDIO"
            scene.display.shading.color_type = "MATERIAL"

    return scene.render.engine


def get_compositor_node_tree(scene, bpy_mod=None, *, create: bool = False):
    """Return the scene's compositor node tree in Blender 5.3.1.

    Blender 5.x uses ``scene.compositing_node_group`` (a ``CompositorNodeTree``
    data-block) rather than the removed ``scene.node_tree``.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        tree = getattr(scene, "compositing_node_group", None)
        if tree is None and create:
            tree = bpy_mod.data.node_groups.new(
                f"OmniForgeCompositor_{scene.name}", "CompositorNodeTree"
            )
            scene.compositing_node_group = tree
        return tree


def configure_compositor_file_output(
    node,
    directory: str | Path,
    file_name: str,
) -> None:
    """Explicitly configure directory and file_name on CompositorNodeOutputFile (5.3.1 API)."""
    if node.bl_idname != "CompositorNodeOutputFile":
        raise TypeError(f"Expected CompositorNodeOutputFile, got {node.bl_idname!r}")
    node.directory = str(directory)
    node.file_name = str(file_name)


@contextlib.contextmanager
def muted_file_output_nodes(scene, bpy_mod=None) -> Iterator[list]:
    """Temporarily set mute = True on all CompositorNodeOutputFile nodes during render_inspect."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    muted_nodes: list[tuple[object, bool]] = []
    seen_trees = set()

    trees = []
    scene_tree = get_compositor_node_tree(scene, bpy_mod=bpy_mod, create=False)
    if scene_tree is not None:
        trees.append(scene_tree)
    for ng in bpy_mod.data.node_groups:
        if ng.bl_idname == "CompositorNodeTree":
            trees.append(ng)

    for tree in trees:
        ptr = tree.as_pointer()
        if ptr in seen_trees:
            continue
        seen_trees.add(ptr)
        for node in tree.nodes:
            if node.bl_idname == "CompositorNodeOutputFile":
                muted_nodes.append((node, bool(node.mute)))
                node.mute = True

    try:
        yield [n for n, _ in muted_nodes]
    finally:
        for node, prev_mute in muted_nodes:
            node.mute = prev_mute


def save_atomic_compressed_blend(
    target_path: str | Path,
    bpy_mod=None,
) -> Path:
    """Save a compressed .blend atomically on the same filesystem (no EXDEV)."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    target = Path(target_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex[:10]}.tmp.blend"

    try:
        bpy_mod.ops.wm.save_as_mainfile(
            filepath=str(tmp_path),
            compress=True,
            copy=True,
            relative_remap=False,
        )
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise
    return target


def purge_orphans(bpy_mod=None) -> int:
    """Purge unused local data-blocks strictly per Blender 5.3.1 contract."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    return int(
        bpy_mod.data.orphans_purge(
            do_local_ids=True,
            do_linked_ids=False,
            do_recursive=True,
        )
    )


def append_collection_from_blend(
    blend_path: str | Path,
    collection_name: str,
    target_parent_collection=None,
    *,
    link: bool = False,
    bpy_mod=None,
):
    """Append (or link) a single named collection from an isolated step .blend file."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    src = Path(blend_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Step output blend not found: {src}")

    with bpy_mod.data.libraries.load(str(src), link=link) as (data_from, data_to):
        if collection_name not in data_from.collections:
            raise KeyError(
                f"Collection {collection_name!r} not found in {src.name}; "
                f"available={list(data_from.collections)}"
            )
        data_to.collections = [collection_name]

    loaded_col = data_to.collections[0]
    parent = target_parent_collection or bpy_mod.context.scene.collection
    if loaded_col.name not in parent.children:
        parent.children.link(loaded_col)
    return loaded_col


def register_exit_cleanup(callback: Callable, bpy_mod=None) -> Callable:
    """Register a cleanup hook in bpy.app.handlers.exit_pre."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    handlers = bpy_mod.app.handlers.exit_pre
    if callback not in handlers:
        handlers.append(callback)
    if callback not in _REGISTERED_CLEANUPS:
        _REGISTERED_CLEANUPS.append(callback)
    return callback


def unregister_exit_cleanup(callback: Optional[Callable] = None, bpy_mod=None) -> None:
    """Remove a specific or all OmniForge cleanup hooks from bpy.app.handlers.exit_pre."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    handlers = bpy_mod.app.handlers.exit_pre
    targets = [callback] if callback is not None else list(_REGISTERED_CLEANUPS)
    for fn in targets:
        if fn in handlers:
            handlers.remove(fn)
        if fn in _REGISTERED_CLEANUPS:
            _REGISTERED_CLEANUPS.remove(fn)


def iter_action_fcurves(action) -> Iterator[Any]:
    """Yield all F-curves from a Blender 5.x Layered Action (layers -> strips -> channelbags -> fcurves).

    Falls back to legacy ``action.fcurves`` only if ``layers`` is absent.
    """
    if action is None:
        return
    layers = getattr(action, "layers", None)
    if layers is not None:
        for layer in layers:
            for strip in getattr(layer, "strips", ()):
                for cb in getattr(strip, "channelbags", ()):
                    for fc in getattr(cb, "fcurves", ()):
                        yield fc
        return
    legacy_fcurves = getattr(action, "fcurves", None)
    if legacy_fcurves is not None:
        for fc in legacy_fcurves:
            yield fc


def insert_keyframe_53(
    target,
    data_path: str,
    *,
    frame: float,
    index: int = -1,
    action_name: str | None = None,
    bpy_mod=None,
):
    """Insert a keyframe on a Blender 5.3.1 object/ID using Layered Actions without legacy fcurves errors.

    Returns the bound ``Action`` data-block.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if target.animation_data is None:
        target.animation_data_create()
    if action_name and target.animation_data.action is None:
        act = bpy_mod.data.actions.new(name=str(action_name))
        target.animation_data.action = act

    ok = target.keyframe_insert(data_path=str(data_path), frame=float(frame), index=int(index))
    if not ok:
        raise RuntimeError(f"keyframe_insert failed for {target!r} path={data_path!r} frame={frame}")
    return target.animation_data.action
