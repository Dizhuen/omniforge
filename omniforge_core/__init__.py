"""OmniForge Core — Pragmatic AI-agent execution kernel for Blender 5.3.1."""

from __future__ import annotations

__version__ = "0.1.0"

_CLEANUP_REGISTERED = False


def _on_blender_exit(*_args) -> None:
    """Cleanup hook invoked via bpy.app.handlers.exit_pre."""
    try:
        from .compat.compat_53 import purge_orphans

        purge_orphans()
    except Exception:
        pass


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
