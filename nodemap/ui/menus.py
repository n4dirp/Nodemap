"""Provide right-click menus and the type-list popover for the minimap buttons."""

import bpy
from bpy.props import StringProperty
from bpy.types import Menu, Operator, Panel

from ..core.buttons import BUTTONS, GROUPS, MENU_ORDER
from ..core.helpers import get_addon_preferences, redraw_ui
from ..core.list_filter import CHIP_LABELS, FILTER_CHIPS
from ..core.state import _state, _toggle_list_chip

_BUTTON_MENU_ID = "NODEMAP_MT_minimap_button"
_BUTTONS_MENU_ID = "NODEMAP_MT_minimap_buttons"
_TYPE_LIST_PANEL_ID = "NODEMAP_PT_list_popover"
_TOGGLE_CHIP_ID = "nodemap.toggle_filter_chip"

_context_button_id: str | None = None


def _active_chips(context) -> set[str]:
    """Return the active quick-filter chips for the current Node Editor area."""
    area = context.area
    if area is None or area.type != "NODE_EDITOR":
        return set()
    return _state(area.as_pointer()).list.chips


def _draw_filter_toggles(layout, context, settings) -> None:
    """Draw one toggle per quick-filter chip for the list popover."""
    active = _active_chips(context)
    options = layout.column()
    options.active = settings.show_type_list and settings.show_filter_chips
    for chip in FILTER_CHIPS:
        icon = "CHECKBOX_HLT" if chip in active else "CHECKBOX_DEHLT"
        options.operator(_TOGGLE_CHIP_ID, text=CHIP_LABELS[chip], icon=icon).chip = chip


def _draw_list_toggles(layout, settings) -> None:
    """Draw type-list toggles for the list button menu."""
    options = layout.column()
    options.active = settings.show_type_list
    options.prop(settings, "use_group_by_type", text="Group by Type")
    options.prop(settings, "show_filter_chips", text="Filter Chips")
    options.prop(settings, "use_follow_active", text="Follow Active")
    options.prop(settings, "show_type_colors", text="Type Colors")


def _draw_move_toggles(layout, settings) -> None:
    """Draw move-related toggles for the move handle menu."""
    layout.prop(settings, "use_snap_to_borders", text="Snap to Borders")


def _draw_frame_toggles(layout, settings) -> None:
    """Draw frame-related toggles for the frame button menu."""
    layout.prop(settings, "use_auto_zoom", text="Auto Zoom")
    layout.prop(settings, "use_follow_view", text="Follow View")


_MENU_SECTION_BUILDERS = {
    "list": _draw_list_toggles,
    "move": _draw_move_toggles,
    "frame": _draw_frame_toggles,
}


class NODEMAP_OT_toggle_filter_chip(Operator):
    """Toggle one quick-filter chip on the node list."""

    bl_idname = _TOGGLE_CHIP_ID
    bl_label = "Toggle List Filter"
    bl_options = {"INTERNAL"}

    chip: StringProperty(name="Filter", description="Quick-filter chip to toggle")

    @classmethod
    def poll(cls, context) -> bool:
        """Return True inside a Node Editor area."""
        area = context.area
        return area is not None and area.type == "NODE_EDITOR"

    def execute(self, context) -> set[str]:
        """Toggle the chip and rebuild the list rows."""
        if self.chip not in FILTER_CHIPS:
            return {"CANCELLED"}
        _toggle_list_chip(_state(context.area.as_pointer()), self.chip)
        redraw_ui("NODE_EDITOR")
        return {"FINISHED"}


class NODEMAP_MT_minimap_button(Menu):
    """Toggle options for the minimap button that opened the menu."""

    bl_idname = _BUTTON_MENU_ID
    bl_label = "Nodemap"

    def draw(self, context):
        """Draw toggle rows relevant to the right-clicked minimap button."""
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout = self.layout
        button_def = BUTTONS.get(_context_button_id) if _context_button_id else None
        menu_group = button_def.menu_group if button_def is not None else "frame"

        # Options
        _MENU_SECTION_BUILDERS[menu_group](layout, settings)

        # Button toggles
        layout.separator()
        layout.menu(_BUTTONS_MENU_ID)


class NODEMAP_MT_minimap_buttons(Menu):
    """Visibility toggles for the minimap buttons."""

    bl_idname = _BUTTONS_MENU_ID
    bl_label = "Buttons"

    def draw(self, context):
        """Draw the minimap button visibility toggles."""
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout = self.layout
        seen_attrs: set[str] = set()
        for group_index, group in enumerate(GROUPS):
            if group_index:
                layout.separator()
            for button_id in MENU_ORDER:
                button_def = BUTTONS[button_id]
                if button_def.group != group:
                    continue
                if button_def.pref_attr in seen_attrs:
                    continue
                seen_attrs.add(button_def.pref_attr)
                layout.prop(settings, button_def.pref_attr, text=button_def.menu_label or button_def.label)

        layout.separator()
        layout.prop(settings, "use_auto_hide_buttons", text="Auto Hide")


class NODEMAP_PT_list_popover(Panel):
    """Type-list options popover opened from the Type List Menu button."""

    bl_idname = _TYPE_LIST_PANEL_ID
    bl_label = "List Options"
    bl_space_type = "TOPBAR"  # dummy, popover-only panel
    bl_region_type = "HEADER"
    bl_ui_units_x = 8

    def draw(self, context):
        """Draw the type-list option toggles."""
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout = self.layout
        layout.use_property_decorate = False

        header, body = layout.panel("NODEMAP_PT_list_rows", default_closed=False)
        header.prop(settings, "show_type_list", text="Node List")
        if body:
            body.active = settings.show_type_list
            col = body.column()
            col.prop(settings, "use_follow_active")
            col.prop(settings, "use_group_by_type", text="Group by Type")
            col.prop(settings, "show_node_count", text="Footer Stats")
            sub = col.row()
            sub.active = settings.show_node_colors
            sub.prop(settings, "show_type_colors", text="Type Colors")

        header, body = layout.panel("NODEMAP_PT_list_search", default_closed=True)
        header.prop(settings, "show_search_bar", text="Search")
        if body:
            body.active = settings.show_search_bar
            col = body.column()
            col.prop(settings, "search_exact_match", text="Exact Match")
            col.prop(settings, "search_case_sensitive", text="Case Sensitive")

        header, body = layout.panel("NODEMAP_PT_list_filters", default_closed=True)
        header.prop(settings, "show_filter_chips", text="Filters")
        if body:
            body.active = settings.show_filter_chips
            _draw_filter_toggles(body, context, settings)


def open_type_list_panel() -> None:
    """Open the type-list options popover at the cursor."""
    try:
        bpy.ops.wm.call_panel(name=_TYPE_LIST_PANEL_ID, keep_open=True)
    except RuntimeError:
        pass


def open_minimap_button_menu(context, button_id: str) -> None:
    """Open the toggle menu for the minimap button with *button_id*."""
    global _context_button_id
    _context_button_id = button_id
    try:
        bpy.ops.wm.call_menu(name=_BUTTON_MENU_ID)
    except RuntimeError:
        _context_button_id = None


classes = (
    NODEMAP_OT_toggle_filter_chip,
    NODEMAP_MT_minimap_button,
    NODEMAP_MT_minimap_buttons,
    NODEMAP_PT_list_popover,
)
