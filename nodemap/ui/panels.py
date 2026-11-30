"""Provide Nodemap panels in the Node Editor.

Provide the header toggle button and the Nodemap sidebar category with
grouped panels for navigation, overlays, and theme.
"""

from bl_ui.utils import PresetPanel
from bpy.types import Panel

from ..core.helpers import get_addon_preferences
from ..core.icons import _icon_id
from ..core.state import _state
from .presets import PRESET_SUBDIR


class NodemapSidebarPanel(Panel):
    """Share sidebar placement and Node Editor polling for Nodemap panels."""

    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Nodemap"

    @classmethod
    def poll(cls, context):
        """Return True only inside the Node Editor."""
        return context.space_data.type == "NODE_EDITOR"


class NODEMAP_PT_settings(NodemapSidebarPanel):
    """Host the minimap toggle, presets, and preferences in the sidebar."""

    bl_label = "Nodemap"
    bl_order = 0

    def draw_header_preset(self, context):
        layout = self.layout
        NODEMAP_PT_presets.draw_panel_header(layout)
        # layout.separator()

    def draw(self, context):
        """Draw the minimap toggle with preset and preferences shortcuts."""
        layout = self.layout
        minimap_state = _state()

        layout.operator(
            "nodemap.toggle",
            text="Minimap",
            depress=minimap_state.enabled,
            icon_value=_icon_id("NODEMAP_ICON"),
        )
        layout.operator("nodemap.open_preferences", text="Preferences", icon="PREFERENCES")


class NODEMAP_PT_navigation(NodemapSidebarPanel):
    """Expose minimap navigation settings."""

    bl_label = "Navigation"
    bl_order = 1

    def draw(self, context):
        """Draw navigation options."""
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout.active = _state().enabled

        flow = layout.grid_flow(row_major=False, columns=1, even_columns=True, even_rows=True, align=True)
        flow.prop(settings, "use_interactive", text="Interactive Map")
        sub = flow.row(align=True)
        sub.active = settings.use_interactive
        sub.prop(settings, "use_animations", text="Animation Effects")
        flow.prop(settings, "use_follow_view", text="Follow View")
        flow.prop(settings, "use_auto_zoom", text="Auto Zoom")


class NODEMAP_PT_overlays(NodemapSidebarPanel):
    """Group the panels that control what appears on the minimap."""

    bl_label = "Overlays"
    bl_order = 2

    def draw(self, context):
        """Leave the content to the child panels."""


class NODEMAP_PT_objects(NodemapSidebarPanel):
    """Expose which editor objects appear on the minimap."""

    bl_label = "Map Objects"
    bl_parent_id = "NODEMAP_PT_overlays"
    bl_order = 0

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

        col = layout.column()
        col.prop(settings, "show_frames", text="Frames")
        col.prop(settings, "show_node_colors", text="Node Colors")
        col.prop(settings, "show_node_outline", text="Node Outline")
        col.prop(settings, "show_socket_indicators", text="Node Sockets")
        col.prop(settings, "show_reroutes", text="Wire Reroutes")
        col.prop(settings, "show_zone_fills", text="Zone Fills")

        header, body = layout.panel("NODEMAP_PT_labels", default_closed=True)
        header.label(text="Labels")
        if body:
            col = body.column()
            col.prop(settings, "show_frame_labels", text="Frame Labels")
            col.prop(settings, "show_node_labels", text="Node Labels")
            col.prop(settings, "compact_node_labels", text="Name Initials")

        header, body = layout.panel("NODEMAP_PT_wires", default_closed=True)
        header.use_property_split = False
        header.prop(settings, "show_wires", text="Wires")
        if body:
            body.active = settings.show_wires
            col = body.column()
            col.use_property_split = True
            col.use_property_decorate = False

            col.prop(settings, "show_wire_color", text="Wire Colors")
            col.prop(settings, "show_dashed_wires", text="Dashed Wires")
            col.prop(settings, "wire_opacity", text="Opacity", slider=True)

            row = col.row(heading="Curving")
            row.prop(settings, "use_custom_noodle_curving", text="")
            sub = row.row()
            sub.active = settings.use_custom_noodle_curving
            sub.prop(settings, "noodle_curving", text="", slider=True)

            col.prop(settings, "wire_thickness", text="Thickness", slider=True)


class NODEMAP_PT_type_list(NodemapSidebarPanel):
    """Expose node list settings."""

    bl_label = "Node List"
    bl_parent_id = "NODEMAP_PT_overlays"
    bl_order = 1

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

        col = body.column()
        col.use_property_split = True
        col.use_property_decorate = False

        col.prop(settings, "use_follow_active", text="Scroll to Active")
        col.prop(settings, "use_group_by_type")
        col.prop(settings, "show_node_count", text="Status Bar")
        sub = col.row(align=True)
        sub.active = settings.show_node_colors
        sub.prop(settings, "show_type_colors", text="Type Colors")
        col.prop(settings, "type_list_position", text="Position")


class NODEMAP_PT_search(NodemapSidebarPanel):
    """Expose node list search settings."""

    bl_label = "Search"
    bl_parent_id = "NODEMAP_PT_type_list"
    bl_order = 0

    def draw_header(self, context):
        """Draw the search bar toggle in the panel header."""
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        self.layout.prop(prefs.settings, "show_search_bar", text="")

    def draw(self, context):
        """Draw search options."""
        layout = self.layout
        prefs = get_addon_preferences(context)
        if prefs is None:
            return
        settings = prefs.settings
        layout.active = _state().enabled and settings.show_type_list and settings.show_search_bar

        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False

        col.prop(settings, "search_exact_match", text="Exact Match")
        col.prop(settings, "search_case_sensitive", text="Case Sensitive")
        col.prop(settings, "search_labels_only", text="Labels Only")


class NODEMAP_PT_frame(NodemapSidebarPanel):
    """Provide shortcuts for framing the node editor view."""

    bl_label = "Frame Nodes"
    bl_parent_id = "NODEMAP_PT_navigation"
    bl_order = 0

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

    bl_label = "Panel Overlays"
    bl_parent_id = "NODEMAP_PT_overlays"
    bl_order = 2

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

        col.prop(settings, "show_list_toggle_button", text="List Toggle")
        col.prop(settings, "show_follow_view_button", text="Follow View")
        col.prop(settings, "show_frame_selected_button", text="Frame Selected")
        col.prop(settings, "show_frame_view_button", text="Frame View")
        col.prop(settings, "show_frame_all_button", text="Frame All")
        col.prop(settings, "show_zoom_buttons", text="Zoom Control")
        col.prop(settings, "show_move_button", text="Move Handle")

        col.separator()
        col.prop(settings, "reserve_button_space", text="Reserve Space")
        col.prop(settings, "use_auto_hide_buttons", text="Auto Hide")


class NODEMAP_PT_theme(NodemapSidebarPanel):
    """Expose minimap theme settings."""

    bl_label = "Theme"
    bl_order = 3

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

        col.prop(settings, "opacity", text="Opacity")

        row = col.row(align=True, heading="View Highlight")
        row.prop(settings, "use_custom_viewport_fill", text="")
        sub = row.row(align=True)
        sub.active = settings.use_custom_viewport_fill
        sub.prop(settings, "viewport_fill_color", text="")

        row = col.row(align=True, heading="Passepartout")
        row.prop(settings, "use_passepartout", text="")
        sub = row.row(align=True)
        sub.active = settings.use_passepartout
        sub.prop(settings, "passepartout_alpha", text="")

        col.prop(settings, "background_type", text="Background")
        col.prop(settings, "use_custom_background", text="Custom Colors")

        if settings.use_custom_background:
            if settings.background_type in {"LINEAR", "VIGNETTE"}:
                col.prop(settings, "high_gradient", text="High")
                col.prop(settings, "low_gradient", text="Low")
            else:
                col.prop(settings, "high_gradient", text="Color")


def draw_minimap_header_button(self, context):
    """Append only the minimap toggle to the Node Editor header."""
    if context.area.type != "NODE_EDITOR":
        return
    layout = self.layout
    space_node_editor = context.space_data
    minimap_state = _state()

    row = layout.row(align=True)
    row.active = space_node_editor.node_tree is not None and space_node_editor.overlay.show_overlays
    row.operator("nodemap.toggle", text="", depress=minimap_state.enabled, icon_value=_icon_id("NODEMAP_ICON"))


class NODEMAP_PT_presets(PresetPanel, Panel):
    """Manage presets for saving and applying minimap configurations."""

    bl_label = "Nodemap Presets"
    preset_subdir = PRESET_SUBDIR
    preset_operator = "script.execute_preset"
    preset_add_operator = "nodemap.preset_add"


classes = (
    NODEMAP_PT_presets,
    NODEMAP_PT_settings,
    NODEMAP_PT_navigation,
    NODEMAP_PT_frame,
    NODEMAP_PT_overlays,
    NODEMAP_PT_objects,
    NODEMAP_PT_type_list,
    NODEMAP_PT_search,
    NODEMAP_PT_buttons,
    NODEMAP_PT_theme,
)
