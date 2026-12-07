"""Provide Nodemap panels in the Node Editor.

Provide the header toggle button and the Nodemap sidebar category with
grouped panels for navigation, overlays, and theme.
"""

from bl_ui.utils import PresetPanel
from bpy.types import Panel

from ..core.helpers import get_addon_preferences
from ..core.icons import _nodemap_icon_id
from ..core.state import _state
from .presets import PRESET_SUBDIR
from .settings_draw import (
    _draw_button_settings,
    _draw_layout_settings,
    _draw_navigation_settings,
    _draw_node_settings,
    _draw_search_settings,
    _draw_theme_settings,
    _draw_type_list_settings,
    _draw_wires_settings,
)


class NodemapSidebarPanel(Panel):
    """Share sidebar placement and Node Editor polling for Nodemap panels."""

    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Nodemap"

    @classmethod
    def poll(cls, context):
        """Return True only inside a Node Editor that holds a node tree."""
        space_node_editor = context.space_data
        return space_node_editor.type == "NODE_EDITOR" and space_node_editor.node_tree is not None


class NODEMAP_PT_settings(NodemapSidebarPanel):
    """Host the minimap toggle, presets, and preferences in the sidebar."""

    bl_label = "Nodemap"
    bl_order = 0

    def draw_header_preset(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.operator("nodemap.open_preferences", text="", icon="PREFERENCES", emboss=False)
        NODEMAP_PT_presets.draw_panel_header(row)

    def draw(self, context):
        """Draw the minimap toggle with preset and preferences shortcuts."""
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        minimap_state = _state()
        prefs = get_addon_preferences(context)
        if prefs is None:
            return

        space_node_editor = context.space_data
        layout.active = space_node_editor.node_tree is not None and space_node_editor.overlay.show_overlays

        layout.operator(
            "nodemap.toggle",
            text="Minimap",
            depress=minimap_state.enabled,
            icon_value=_nodemap_icon_id(),
        )
        col = layout.column(align=True)
        col.prop(prefs.settings, "show_by_default", text="Show by Default")
        col.prop(prefs.settings, "show_header_button", text="Header Button")


class NODEMAP_PT_navigation(NodemapSidebarPanel):
    """Expose minimap navigation settings."""

    bl_label = "Navigation"

    def draw(self, context):
        """Draw navigation options."""
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        layout.active = _state().enabled
        _draw_navigation_settings(layout, prefs.settings)


class NODEMAP_PT_overlays(NodemapSidebarPanel):
    """Group the panels that control what appears on the minimap."""

    bl_label = "Overlays"

    def draw(self, context):
        """Leave the content to the child panels."""
        pass


class NODEMAP_PT_objects(NodemapSidebarPanel):
    """Expose which editor objects appear on the minimap."""

    bl_label = "Objects"
    bl_parent_id = "NODEMAP_PT_overlays"

    def draw(self, context):
        """Draw object visibility options and their subpanels."""
        layout = self.layout
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout.active = _state().enabled
        layout.use_property_split = True
        layout.use_property_decorate = False

        _draw_node_settings(layout, settings)

        header, body = layout.panel("NODEMAP_PT_wires")
        header.use_property_split = False
        header.prop(settings, "show_wires", text="Wires")
        if body:
            body.active = settings.show_wires
            body.use_property_split = True
            body.use_property_decorate = False
            _draw_wires_settings(body, settings)


class NODEMAP_PT_type_list(NodemapSidebarPanel):
    """Expose node list settings."""

    bl_label = "Node List"
    bl_parent_id = "NODEMAP_PT_overlays"

    @classmethod
    def poll(cls, context):
        """Return True only when the interactive map is enabled."""
        if not super().poll(context):
            return False
        prefs = get_addon_preferences(context)
        return prefs is not None and prefs.settings.use_interactive

    def draw_header(self, context):
        """Draw the node list toggle in the panel header."""
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        self.layout.prop(prefs.settings, "show_type_list", text="")

    def draw(self, context):
        """Draw node list options."""
        layout = self.layout
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout.active = _state().enabled

        body = layout.column()
        body.active = settings.show_type_list
        body.use_property_split = True
        body.use_property_decorate = False

        _draw_type_list_settings(body, settings)


class NODEMAP_PT_search(NodemapSidebarPanel):
    """Expose node list search settings."""

    bl_label = "Search"
    bl_parent_id = "NODEMAP_PT_type_list"

    def draw(self, context):
        """Draw search options."""
        layout = self.layout
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout.active = _state().enabled and settings.show_type_list

        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False

        _draw_search_settings(col, settings)


class NODEMAP_PT_frame(NodemapSidebarPanel):
    """Provide shortcuts for framing the node editor view."""

    bl_label = "Frame Nodes"
    bl_parent_id = "NODEMAP_PT_navigation"

    def draw(self, context):
        """Draw the frame operators."""
        layout = self.layout
        layout.active = _state().enabled

        row = layout.row(align=True)
        row.operator("nodemap.frame_selected", text="Selected")
        row.operator("nodemap.frame_view", text="View")
        row.operator("nodemap.frame_all", text="All")


class NODEMAP_PT_buttons(NodemapSidebarPanel):
    """Expose minimap overlay button settings."""

    bl_label = "Buttons"
    bl_parent_id = "NODEMAP_PT_overlays"

    @classmethod
    def poll(cls, context):
        """Return True only when the interactive map is enabled."""
        if not super().poll(context):
            return False
        prefs = get_addon_preferences(context)
        return prefs is not None and prefs.settings.use_interactive

    def draw(self, context):
        """Draw overlay button options."""
        layout = self.layout
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout.active = _state().enabled

        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False

        _draw_button_settings(col, settings)


class NODEMAP_PT_theme(NodemapSidebarPanel):
    """Expose minimap theme settings."""

    bl_label = "Theme"

    def draw(self, context):
        """Draw opacity, highlight, and background options."""
        layout = self.layout
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout.active = _state().enabled

        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False

        _draw_theme_settings(col, settings)


class NODEMAP_PT_layout(NodemapSidebarPanel):
    """Expose minimap layout and docking settings."""

    bl_label = "Layout"

    def draw(self, context):
        """Draw dock mode and position options."""
        layout = self.layout
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout.active = _state().enabled

        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False

        _draw_layout_settings(col, settings)


def draw_minimap_header_button(self, context) -> None:
    """Append only the minimap toggle to the Node Editor header."""
    if context.area.type != "NODE_EDITOR":
        return
    prefs = get_addon_preferences(context)
    if prefs is None or not prefs.settings.show_header_button:
        return
    layout = self.layout
    space_node_editor = context.space_data
    minimap_state = _state()

    row = layout.row(align=True)
    row.active = space_node_editor.node_tree is not None and space_node_editor.overlay.show_overlays
    row.operator("nodemap.toggle", text="", depress=minimap_state.enabled, icon_value=_nodemap_icon_id())


class NODEMAP_PT_presets(PresetPanel, Panel):
    """Manage presets for saving and applying minimap configurations."""

    bl_label = "Nodemap Presets"
    preset_subdir = PRESET_SUBDIR
    preset_operator = "script.execute_preset"
    preset_add_operator = "nodemap.preset_add"


classes = (
    NODEMAP_PT_presets,
    NODEMAP_PT_settings,
    NODEMAP_PT_layout,
    NODEMAP_PT_navigation,
    NODEMAP_PT_frame,
    NODEMAP_PT_overlays,
    NODEMAP_PT_objects,
    NODEMAP_PT_type_list,
    NODEMAP_PT_search,
    NODEMAP_PT_buttons,
    NODEMAP_PT_theme,
)
