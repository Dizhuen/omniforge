"""OmniForge Core — Pragmatic AI-agent execution kernel for Blender 5.3.1."""

from __future__ import annotations

import logging

__version__ = "1.0.0"

bl_info = {
    "name": "OmniForge Core",
    "author": "OmniForge Contributors",
    "version": (1, 0, 0),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar > OmniForge",
    "description": "Pragmatic AI-agent execution kernel for Blender 5.3.1",
    "category": "3D View",
}

_LOGGER = logging.getLogger(__name__)
_CLEANUP_REGISTERED = False


def _on_blender_exit(*_args) -> None:
    """Cleanup hook invoked via bpy.app.handlers.exit_pre."""
    try:
        from .compat.compat_53 import purge_orphans

        purge_orphans()
    except RuntimeError as exc:
        _LOGGER.warning("OmniForge exit_pre orphans_purge skipped: %s", exc)


def register() -> None:
    global _CLEANUP_REGISTERED
    from .compat.compat_53 import ensure_blender_53, register_exit_cleanup
    from .ui import panel_host

    ensure_blender_53()
    panel_host.register()
    if not _CLEANUP_REGISTERED:
        register_exit_cleanup(_on_blender_exit)
        _CLEANUP_REGISTERED = True


def unregister() -> None:
    global _CLEANUP_REGISTERED
    from .compat.compat_53 import unregister_exit_cleanup
    from .ui import panel_host

    panel_host.unregister()
    if _CLEANUP_REGISTERED:
        unregister_exit_cleanup(_on_blender_exit)
        _CLEANUP_REGISTERED = False
