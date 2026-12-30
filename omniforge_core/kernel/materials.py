"""Structural material deduplication for Blender 5.3.1 (.001-.999 suffix cleanup)."""

from __future__ import annotations

import re
from typing import Any

from ..compat.compat_53 import purge_orphans

_SUFFIX_RE = re.compile(r"^(?P<base>.+)\.(?P<num>\d{3})$")


def _strip_numeric_suffix(name: str) -> tuple[str, int | None]:
    """Return (base_name, numeric_suffix_or_None) for a Blender data-block name."""
    match = _SUFFIX_RE.match(name)
    if match is None:
        return name, None
    return match.group("base"), int(match.group("num"))


def _round_value(val: Any) -> Any:
    """Convert a Blender RNA socket default_value into a hashable, deterministic tuple/scalar."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return round(val, 4)
    try:
        items = list(val)
    except TypeError:
        return str(val)
    out: list[Any] = []
    for item in items:
        if isinstance(item, float):
            out.append(round(item, 4))
        elif isinstance(item, (bool, int, str)):
            out.append(item)
        else:
            out.append(str(item))
    return tuple(out)


def _socket_signature(sock) -> tuple[Any, ...]:
    """Capture a node input socket's name, link state, and unlinked default value."""
    is_linked = bool(getattr(sock, "is_linked", False))
    if is_linked:
        return (sock.name, True, None)
    default_val = _round_value(getattr(sock, "default_value", None)) if hasattr(sock, "default_value") else None
    return (sock.name, False, default_val)


def _node_signature(node) -> tuple[Any, ...]:
    """Build a structural signature for a single shader node (ignoring node.name)."""
    bl_id = str(getattr(node, "bl_idname", ""))
    extra: list[Any] = []

    if bl_id == "ShaderNodeTexImage":
        img = getattr(node, "image", None)
        if img is None:
            extra.append(("image", None))
        else:
            img_base, _ = _strip_numeric_suffix(img.name)
            size_xy = (int(img.size[0]), int(img.size[1])) if len(img.size) >= 2 else (0, 0)
            cs_settings = getattr(img, "colorspace_settings", None)
            cs_name = str(getattr(cs_settings, "name", "")) if cs_settings is not None else ""
            packed = getattr(img, "packed_file", None)
            packed_len = len(packed.data) if packed is not None else 0
            extra.append(("image", img_base, size_xy, cs_name, str(img.filepath), packed_len))
        extra.append(("projection", str(getattr(node, "projection", ""))))
        extra.append(("extension", str(getattr(node, "extension", ""))))
        extra.append(("interpolation", str(getattr(node, "interpolation", ""))))
    elif bl_id == "ShaderNodeValToRGB":
        ramp = getattr(node, "color_ramp", None)
        if ramp is not None:
            elems = tuple(
                (round(float(e.position), 4), _round_value(e.color))
                for e in ramp.elements
            )
            extra.append(("ramp", str(ramp.color_mode), str(ramp.interpolation), elems))
    else:
        for attr in (
            "distribution",
            "subsurface_method",
            "operation",
            "blend_type",
            "data_type",
            "noise_type",
            "noise_dimensions",
            "feature",
            "distance",
            "wave_type",
            "bands_direction",
            "wave_profile",
            "vector_type",
            "space",
            "color_space",
        ):
            if hasattr(node, attr):
                extra.append((attr, str(getattr(node, attr))))

    inputs_sig = tuple(_socket_signature(inp) for inp in getattr(node, "inputs", ()))
    return (bl_id, tuple(extra), inputs_sig)


def material_structural_signature(mat) -> tuple[Any, ...]:
    """Compute a deterministic structural signature for a Blender material.

    Compares node types, link count & topology, Principled BSDF & shader node scalar/color
    inputs, ColorRamp stops, and TEX_IMAGE image names/dimensions/colorspace.
    Never sets mat.use_nodes = True (Blender 5.3.1 DeprecationWarning-free).
    """
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return (
            "no_node_tree",
            _round_value(getattr(mat, "diffuse_color", ())),
            round(float(getattr(mat, "metallic", 0.0)), 4),
            round(float(getattr(mat, "roughness", 0.0)), 4),
        )

    node_sigs = sorted(_node_signature(n) for n in nt.nodes)
    link_sigs = sorted(
        (
            str(lnk.from_node.bl_idname),
            str(lnk.from_socket.name),
            str(lnk.to_node.bl_idname),
            str(lnk.to_socket.name),
        )
        for lnk in nt.links
    )
    return (
        "node_tree",
        len(nt.nodes),
        len(nt.links),
        tuple(node_sigs),
        tuple(link_sigs),
        bool(getattr(mat, "use_backface_culling", False)),
    )


def deduplicate_materials(bpy_mod=None) -> dict[str, Any]:
    """Deduplicate .001-.999 material copies ONLY when their structural signatures match.

    Materials sharing a base name (e.g. ``Mat_Wood`` and ``Mat_Wood.001``) are merged onto
    the canonical material only if their node trees, Principled BSDF inputs, link counts,
    and TEX_IMAGE textures match. Distinct materials that merely share a base name are
    preserved untouched. Orphaned duplicates are removed via ``purge_orphans()``.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    # Group all local (non-library-linked) materials by base name
    groups: dict[str, list[tuple[int, Any]]] = {}
    for mat in list(bpy_mod.data.materials):
        if getattr(mat, "library", None) is not None:
            continue
        base_name, suffix_num = _strip_numeric_suffix(mat.name)
        sort_key = -1 if suffix_num is None else suffix_num
        groups.setdefault(base_name, []).append((sort_key, mat))

    remap: dict[str, Any] = {}
    remap_names: dict[str, str] = {}

    for base_name, entries in groups.items():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda item: (item[0], item[1].name))
        canonical_by_sig: dict[tuple[Any, ...], Any] = {}
        for _, mat in entries:
            sig = material_structural_signature(mat)
            canonical = canonical_by_sig.get(sig)
            if canonical is None:
                canonical_by_sig[sig] = mat
            elif mat != canonical:
                remap[mat.name] = canonical
                remap_names[mat.name] = canonical.name

    if not remap:
        return {
            "remapped_count": 0,
            "remapped": {},
            "purged_orphans": 0,
            "remaining_materials": len(bpy_mod.data.materials),
        }

    # Reassign all mesh material slots explicitly
    for mesh in list(bpy_mod.data.meshes):
        for idx in range(len(mesh.materials)):
            mat = mesh.materials[idx]
            if mat is not None and mat.name in remap:
                mesh.materials[idx] = remap[mat.name]

    # Reassign object-linked material slots
    for obj in list(bpy_mod.data.objects):
        for slot in getattr(obj, "material_slots", ()):
            if slot.material is not None and slot.material.name in remap:
                slot.material = remap[slot.material.name]

    # Remap any remaining data-block users (e.g. Geometry Nodes) and clear fake user on duplicates
    for dup_name, canonical in remap.items():
        dup_mat = bpy_mod.data.materials.get(dup_name)
        if dup_mat is not None and dup_mat != canonical:
            dup_mat.user_remap(canonical)
            if dup_mat.use_fake_user:
                dup_mat.use_fake_user = False

    purged = purge_orphans(bpy_mod=bpy_mod)
    return {
        "remapped_count": len(remap_names),
        "remapped": remap_names,
        "purged_orphans": purged,
        "remaining_materials": len(bpy_mod.data.materials),
    }
