"""Blender 5.3.1 compatibility layer package."""

from .compat_53 import (
    TARGET_BLENDER_VERSION,
    BlenderVersionError,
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

__all__ = [
    "TARGET_BLENDER_VERSION",
    "BlenderVersionError",
    "append_collection_from_blend",
    "configure_compositor_file_output",
    "configure_render_engine",
    "disable_auto_run_scripts",
    "ensure_blender_53",
    "force_cpu_compositor",
    "get_compositor_node_tree",
    "muted_file_output_nodes",
    "purge_orphans",
    "register_exit_cleanup",
    "save_atomic_compressed_blend",
    "unregister_exit_cleanup",
]
