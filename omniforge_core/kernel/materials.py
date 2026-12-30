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


def _socket_index(sockets, sock) -> int:
    """Return the deterministic 0-based index of a socket in a node's inputs/outputs."""
    for idx, candidate in enumerate(sockets):
        if candidate == sock:
            return idx
    return -1


def _socket_signature(idx: int, sock) -> tuple[Any, ...]:
    """Capture a node input socket's index, name, link state, and unlinked default value."""
    is_linked = bool(getattr(sock, "is_linked", False))
    if is_linked:
        return (idx, sock.name, True, None)
    default_val = _round_value(getattr(sock, "default_value", None)) if hasattr(sock, "default_value") else None
    return (idx, sock.name, False, default_val)


def _node_signature(node, visited_trees: frozenset[int] = frozenset()) -> tuple[Any, ...]:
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
    elif bl_id in ("ShaderNodeValue", "ShaderNodeRGB"):
        outputs = getattr(node, "outputs", ())
        if len(outputs) > 0 and hasattr(outputs[0], "default_value"):
            extra.append(("output0_default", _round_value(outputs[0].default_value)))
        else:
            extra.append(("output0_default", None))
    elif bl_id == "ShaderNodeGroup":
        sub_tree = getattr(node, "node_tree", None)
        if sub_tree is None:
            extra.append(("node_tree", None))
        else:
            sub_base, _ = _strip_numeric_suffix(str(getattr(sub_tree, "name", "")))
            sub_ptr = sub_tree.as_pointer() if hasattr(sub_tree, "as_pointer") else id(sub_tree)
            if sub_ptr in visited_trees:
                extra.append(("node_tree_cycle", sub_base))
            else:
                extra.append(
                    (
                        "node_tree",
                        sub_base,
                        _node_tree_signature(sub_tree, visited_trees | {sub_ptr}),
                    )
                )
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
            "use_clamp",
        ):
            if hasattr(node, attr):
                extra.append((attr, str(getattr(node, attr))))

    inputs_sig = tuple(_socket_signature(idx, inp) for idx, inp in enumerate(getattr(node, "inputs", ())))
    return (bl_id, tuple(extra), inputs_sig)


def _node_tree_signature(nt, visited_trees: frozenset[int] = frozenset()) -> tuple[Any, ...]:
    """Compute a deterministic canonical-ID graph signature for a Blender shader node tree.

    Uses iterative Weisfeiler-Leman neighborhood refinement so each node receives a
    deterministic canonical rank based on its intrinsic signature and link topology,
    independent of ``node.name`` and node creation order, while distinguishing distinct
    instances of the same ``bl_idname`` and detecting swapped links.
    """
    nodes = list(nt.nodes)
    links = list(nt.links)

    node_ptrs: list[int] = []
    base_sigs: dict[int, tuple[Any, ...]] = {}
    for n in nodes:
        ptr = n.as_pointer() if hasattr(n, "as_pointer") else id(n)
        node_ptrs.append(ptr)
        base_sigs[ptr] = _node_signature(n, visited_trees)

    incoming: dict[int, list[tuple[int, int, str, int, str]]] = {p: [] for p in node_ptrs}
    outgoing: dict[int, list[tuple[int, str, int, int, str]]] = {p: [] for p in node_ptrs}
    raw_links: list[tuple[int, int, str, int, int, str]] = []

    for lnk in links:
        fn = lnk.from_node
        tn = lnk.to_node
        fptr = fn.as_pointer() if hasattr(fn, "as_pointer") else id(fn)
        tptr = tn.as_pointer() if hasattr(tn, "as_pointer") else id(tn)
        fs_idx = _socket_index(getattr(fn, "outputs", ()), lnk.from_socket)
        ts_idx = _socket_index(getattr(tn, "inputs", ()), lnk.to_socket)
        fs_name = str(lnk.from_socket.name)
        ts_name = str(lnk.to_socket.name)
        raw_links.append((fptr, fs_idx, fs_name, tptr, ts_idx, ts_name))
        if tptr in incoming:
            incoming[tptr].append((fptr, fs_idx, fs_name, ts_idx, ts_name))
        if fptr in outgoing:
            outgoing[fptr].append((fs_idx, fs_name, tptr, ts_idx, ts_name))

    # Initial rank compression from base_sigs (order-independent, pointer-independent)
    unique_base = sorted(set(base_sigs.values()))
    base_to_rank = {sig: idx for idx, sig in enumerate(unique_base)}
    ranks: dict[int, int] = {p: base_to_rank[base_sigs[p]] for p in node_ptrs}

    # Iterative canonical refinement across graph topology
    max_rounds = min(len(node_ptrs), 8)
    for _ in range(max_rounds):
        refined: dict[int, tuple[Any, ...]] = {}
        for p in node_ptrs:
            in_sig = tuple(
                sorted((ranks.get(src, -1), fs_i, fs_n, ts_i, ts_n) for (src, fs_i, fs_n, ts_i, ts_n) in incoming[p])
            )
            out_sig = tuple(
                sorted((fs_i, fs_n, ranks.get(dst, -1), ts_i, ts_n) for (fs_i, fs_n, dst, ts_i, ts_n) in outgoing[p])
            )
            refined[p] = (ranks[p], in_sig, out_sig)

        unique_refined = sorted(set(refined.values()))
        ref_to_rank = {sig: idx for idx, sig in enumerate(unique_refined)}
        new_ranks = {p: ref_to_rank[refined[p]] for p in node_ptrs}
        if len(unique_refined) == len(set(ranks.values())) and new_ranks == ranks:
            break
        ranks = new_ranks

    canonical_nodes = tuple(sorted((ranks[p], base_sigs[p]) for p in node_ptrs))
    canonical_links = tuple(
        sorted(
            (
                ranks.get(fptr, -1),
                fs_idx,
                fs_name,
                ranks.get(tptr, -1),
                ts_idx,
                ts_name,
            )
            for (fptr, fs_idx, fs_name, tptr, ts_idx, ts_name) in raw_links
        )
    )
    return (len(nodes), len(links), canonical_nodes, canonical_links)


def material_structural_signature(mat) -> tuple[Any, ...]:
    """Compute a deterministic structural signature for a Blender material.

    Compares canonical node IDs, link count & topology, Principled BSDF & shader node
    scalar/color inputs, Value/RGB generator outputs, ShaderNodeGroup node trees,
    ColorRamp stops, and TEX_IMAGE image names/dimensions/colorspace.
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

    nt_ptr = nt.as_pointer() if hasattr(nt, "as_pointer") else id(nt)
    tree_sig = _node_tree_signature(nt, frozenset({nt_ptr}))
    return (
        "node_tree",
        tree_sig,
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
