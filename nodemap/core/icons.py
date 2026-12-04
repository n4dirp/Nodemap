"""Manage custom preview icons for Nodemap UI.

Own a ``previews`` collection that is populated on registration and cleared
on unregistration. Uses a mutable dict so submodules can resolve icons by
name without import-order coupling.
"""

import os

import bpy
from bpy.utils import previews

from .constants import TEXT_LUMINANCE_B, TEXT_LUMINANCE_G, TEXT_LUMINANCE_R
from .theme import _theme_rgba

_previews = None
_icons: dict[str, bpy.types.ImagePreview] = {}


def _addon_icon_dir():
    """Return the addon root directory containing icon assets."""
    return os.path.dirname(os.path.dirname(__file__))


def _load_icons() -> None:
    """Load custom icons from the addon directory into the registry."""
    global _previews
    if _previews is not None:
        return
    _previews = previews.new()
    icon_dir = os.path.join(_addon_icon_dir(), "icons")
    _icons["NODEMAP_ICON"] = _previews.load("NODEMAP_ICON", os.path.join(icon_dir, "nodemap.png"), "IMAGE")
    _icons["NODEMAP_ICON_DARK"] = _previews.load(
        "NODEMAP_ICON_DARK", os.path.join(icon_dir, "nodemap_dark.png"), "IMAGE"
    )


def _unload_icons() -> None:
    """Release custom icon previews and clear the registry."""
    global _previews
    _icons.clear()
    if _previews is not None:
        previews.remove(_previews)
        _previews = None


def _icon_id(name: str) -> int:
    """Return the icon id for the named preview, or 0 if missing."""
    preview = _icons.get(name)
    return preview.icon_id if preview is not None else 0


def _nodemap_icon_id() -> int:
    """Return the toggle icon id that contrasts with the current button theme."""
    inner = _theme_rgba("user_interface.wcol_regular.inner", (0.329, 0.329, 0.329, 1.0))
    luminance = inner[0] * TEXT_LUMINANCE_R + inner[1] * TEXT_LUMINANCE_G + inner[2] * TEXT_LUMINANCE_B
    # Light button backgrounds (luminance >= 0.5) need the dark glyph variant.
    name = "NODEMAP_ICON_DARK" if luminance >= 0.5 else "NODEMAP_ICON"
    return _icon_id(name)
