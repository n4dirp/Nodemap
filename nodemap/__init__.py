"""Register the Nodemap entry point.

Register add-on classes, draw handlers, header UI, keymaps, and preset
paths. The POST_PIXEL handler in the Node Editor drives minimap rendering,
while the modal operator auto-starts per window when interactive mode is on.
"""

# Nodemap - Blender Extension.
# Minimap overlay for the Node Editor.
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import os

import bpy
from bpy.types import SpaceNodeEditor

from .core.icons import _load_icons, _unload_icons
from .core.state import (
    _cleanup_button_hide_timers,
    _cleanup_shared_tree_caches,
    _ensure_area_states,
    _minimap_window_operators,
    _register_file_loaded_handler,
    _register_snapshot_dirty_handler,
    _register_snapshot_refresh_timer,
    _registration_state,
    _unregister_file_loaded_handler,
    _unregister_snapshot_dirty_handler,
    _unregister_snapshot_refresh_timer,
)
from .core.theme import _srgb_to_linear
from .draw.batch_build import _clear_quad_indices
from .draw.icon_textures import _clear_icon_textures
from .draw.overlay import draw_minimap
from .ops.navigate import classes as operator_classes
from .ui.menus import classes as menu_classes
from .ui.panels import classes as panel_classes
from .ui.panels import draw_minimap_header_button
from .ui.preferences import _update_logger_from_prefs
from .ui.preferences import classes as prefs_classes
from .ui.presets import classes as preset_classes

ADDON_DIR = os.path.dirname(__file__)

logger = logging.getLogger(__package__)
logger.propagate = False
logger.addHandler(logging.NullHandler())

classes = (
    *prefs_classes,
    *preset_classes,
    *menu_classes,
    *operator_classes,
    *panel_classes,
)

_draw_handler = None
addon_keymap_bindings: list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]] = []


def _register_keymaps() -> None:
    """Register the Ctrl+M toggle shortcut in the add-on keyconfig."""
    window_manager = bpy.context.window_manager
    addon_keyconfig = window_manager.keyconfigs.addon
    if not addon_keyconfig:
        return
    node_editor_keymap = addon_keyconfig.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
    toggle_keymap_item = node_editor_keymap.keymap_items.new("nodemap.toggle", type="M", value="PRESS", ctrl=True)
    addon_keymap_bindings.append((node_editor_keymap, toggle_keymap_item))


def _unregister_keymaps() -> None:
    """Remove all keymap items registered by this add-on."""
    for node_editor_keymap, toggle_keymap_item in addon_keymap_bindings:
        node_editor_keymap.keymap_items.remove(toggle_keymap_item)
    addon_keymap_bindings.clear()


def register():
    """Register classes, draw handler, header button, and keymaps."""
    for cls in classes:
        bpy.utils.register_class(cls)

    _load_icons()
    _update_logger_from_prefs()

    global _draw_handler
    _draw_handler = SpaceNodeEditor.draw_handler_add(
        draw_minimap,
        (),
        "WINDOW",
        "POST_PIXEL",
    )

    bpy.types.NODE_HT_header.append(draw_minimap_header_button)

    _ensure_area_states()
    _register_snapshot_dirty_handler()
    _register_file_loaded_handler()
    _register_snapshot_refresh_timer()

    _registration_state["done"] = True

    _register_keymaps()

    bpy.utils.register_preset_path(ADDON_DIR)


def unregister():
    """Unregister preset paths, keymaps, draw handler, and classes."""

    bpy.utils.unregister_preset_path(ADDON_DIR)

    _unregister_keymaps()

    global _draw_handler
    if _draw_handler is not None:
        try:
            SpaceNodeEditor.draw_handler_remove(_draw_handler, "WINDOW")
        except (ValueError, RuntimeError):
            pass
        _draw_handler = None

    try:
        bpy.types.NODE_HT_header.remove(draw_minimap_header_button)
    except (ValueError, RuntimeError):
        pass

    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass

    _minimap_window_operators.clear()
    _unregister_file_loaded_handler()
    _unregister_snapshot_dirty_handler()
    _unregister_snapshot_refresh_timer()
    _cleanup_shared_tree_caches()
    _cleanup_button_hide_timers()
    _clear_icon_textures()
    _clear_quad_indices()
    _srgb_to_linear.cache_clear()
    _registration_state["done"] = False

    _unload_icons()
