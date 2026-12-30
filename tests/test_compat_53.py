"""Live unit tests for compat_53.py against bpy==5.3.1."""

from __future__ import annotations

import tomllib
from pathlib import Path

import bpy
import pytest

import omniforge_core
from omniforge_core.compat.compat_53 import (
    append_collection_from_blend,
    configure_compositor_file_output,
    configure_render_engine,
    disable_auto_run_scripts,
    ensure_blender_53,
    force_cpu_compositor,
    get_compositor_node_tree,
    muted_file_output_nodes,
    purge_orphans,
    register_exit_cleanup,
    save_atomic_compressed_blend,
    unregister_exit_cleanup,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_blender_manifest_version_bounds():
    manifest_path = REPO_ROOT / "omniforge_core" / "blender_manifest.toml"
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["type"] == "add-on"
    assert data["blender_version_min"] == "5.3.0"
    assert "blender_version_max" not in data


def test_ensure_blender_53_live():
    ver = ensure_blender_53(bpy)
    assert ver >= (5, 3, 0)
    assert ver == (5, 3, 1)


def test_disable_auto_run_scripts():
    disable_auto_run_scripts(bpy)
    assert bpy.context.preferences.filepaths.use_scripts_auto_execute is False


def test_render_engine_and_cpu_compositor():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    assert configure_render_engine(scene, "BLENDER_WORKBENCH", force_cpu=True) == "BLENDER_WORKBENCH"
    assert scene.render.compositor_device == "CPU"

    assert configure_render_engine(scene, "CYCLES", samples=8, use_denoising=False, force_cpu=True) == "CYCLES"
    assert scene.cycles.device == "CPU"
    assert scene.cycles.samples == 8
    assert scene.render.compositor_device == "CPU"

    assert configure_render_engine(scene, "BLENDER_EEVEE", force_cpu=False) == "BLENDER_EEVEE"
    assert force_cpu_compositor(scene) == "CPU"

    with pytest.raises(ValueError):
        configure_render_engine(scene, "UNKNOWN_ENGINE")


def test_compositor_file_output_and_muting(tmp_path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    tree = get_compositor_node_tree(scene, bpy_mod=bpy, create=True)
    assert tree is not None

    out_node = tree.nodes.new("CompositorNodeOutputFile")
    configure_compositor_file_output(out_node, tmp_path, "comp_pass_")
    assert out_node.directory == str(tmp_path)
    assert out_node.file_name == "comp_pass_"
    assert out_node.mute is False

    with muted_file_output_nodes(scene, bpy_mod=bpy) as muted:
        assert len(muted) == 1
        assert out_node.mute is True

    assert out_node.mute is False


def test_atomic_compressed_save_append_and_orphans_purge(tmp_path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("forge::step::compat_test")
    bpy.context.scene.collection.children.link(col)
    mesh = bpy.data.meshes.new("m_box")
    obj = bpy.data.objects.new("o_box", mesh)
    col.objects.link(obj)

    saved = save_atomic_compressed_blend(tmp_path / "step.blend", bpy_mod=bpy)
    assert saved.is_file()
    assert saved.stat().st_size > 0
    # Verify compressed header (Zstandard magic 0x28 0xB5 0x2F 0xFD or gzip)
    magic = saved.read_bytes()[:4]
    assert magic[:4] == b"\x28\xb5\x2f\xfd" or magic[:2] == b"\x1f\x8b", f"Expected compressed blend magic, got {magic!r}"

    bpy.ops.wm.read_factory_settings(use_empty=True)
    appended = append_collection_from_blend(saved, "forge::step::compat_test", link=False, bpy_mod=bpy)
    assert appended.name == "forge::step::compat_test"
    assert len(list(appended.all_objects)) == 1

    # Create orphan mesh and verify purge_orphans removes it
    orphan_mesh = bpy.data.meshes.new("orphan_mesh_block")
    assert orphan_mesh.name in bpy.data.meshes
    purged = purge_orphans(bpy_mod=bpy)
    assert purged >= 1
    assert "orphan_mesh_block" not in bpy.data.meshes


def test_exit_pre_cleanup_and_addon_register():
    called = []

    def cb(*_args):
        called.append(True)

    register_exit_cleanup(cb, bpy_mod=bpy)
    assert cb in bpy.app.handlers.exit_pre
    unregister_exit_cleanup(cb, bpy_mod=bpy)
    assert cb not in bpy.app.handlers.exit_pre

    omniforge_core.register()
    assert hasattr(bpy.types, "OMNIFORGE_PT_main_panel")
    omniforge_core.unregister()
