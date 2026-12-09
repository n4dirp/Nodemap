"""Shared draw helpers for Nodemap setting groups.

Used by both the add-on preferences page and the Node Editor sidebar panels
so a setting group is drawn in exactly one place. ``advanced=True`` shows
the extra options that only the preferences page needs; the sidebar passes
False (the default) and keeps the shorter, common-set layout.
"""

from ..core.helpers import _reduce_motion_enabled


def _draw_navigation_settings(layout, settings, advanced: bool = False) -> None:
    """Draw the navigation settings (interaction, follow, zoom behavior)."""
    col = layout.column(align=True)
    col.prop(settings, "use_interactive", text="Interactive Map")
    sub = col.row(align=True)
    sub.active = settings.use_interactive and not _reduce_motion_enabled()
    sub.prop(settings, "use_animations", text="Animation Effects")
    col.separator()
    col.prop(settings, "use_follow_view", text="Follow View")
    col.prop(settings, "use_auto_zoom", text="Auto Zoom")

    if not advanced:
        return
    col.separator()

    interaction = layout.column(align=True)
    interaction.active = settings.use_interactive
    col = interaction.column()
    col.prop(settings, "left_click_action", text="Left Click")
    col.prop(settings, "right_click_action", text="Right Click")
    interaction.separator()
    col = interaction.column()
    col.prop(settings, "left_drag_action", text="Left Drag")
    col.prop(settings, "right_drag_action", text="Right Drag")
    interaction.separator()
    interaction.row().prop(settings, "scroll_wheel_mode", expand=True)
    interaction.separator()
    _draw_key_modifiers(interaction)


def _draw_key_modifiers(layout) -> None:
    """Draw the key-modifiers reference box for the Navigation section."""
    split = layout.split(factor=0.4)

    row = split.row(align=True)
    row.alignment = "RIGHT"
    row.label(text="Key Modifiers")

    box = split.box().column()

    shortcuts = [
        ("Ctrl Drag", "Pan View"),
        ("Shift Drag", "Frame Region (Minimap)"),
        ("Alt Drag", "Frame Region (Editor)"),
        ("Alt Scroll", "Toggle Zoom"),
    ]

    for shortcut, action in shortcuts:
        split = box.split(factor=0.2, align=True)
        split.label(text=shortcut)
        split.label(text=action)


def _draw_layout_settings(layout, settings, advanced: bool = False) -> None:
    """Draw the docking and position settings for the minimap layout."""

    layout.row().prop(settings, "dock_mode", text="Dock Mode", expand=advanced)
    layout.separator()
    if settings.dock_mode == "CORNER":
        layout.prop(settings, "corner_position", text="Corner")
    elif settings.dock_mode == "EDGE":
        layout.prop(settings, "edge_position", text="Edge")
    else:  # FREE
        col = layout.column(align=True)
        col.prop(settings, "offset_x", text="Offset X")
        col.prop(settings, "offset_y", text="Offset Y")
        col.prop(settings, "use_snap_to_borders", text="Snap to Borders")

    if not advanced:
        return
    layout.separator()
    col = layout.column(align=True)
    col.prop(settings, "minimap_width", text="Size X")
    col.prop(settings, "minimap_height", text="Size Y")
    if settings.show_type_list:
        col.separator()
        col.prop(settings, "minimap_width_with_list", text="Size X (with List)")
        col.prop(settings, "minimap_height_with_list", text="Size Y (with List)")
    col.separator()
    col.prop(settings, "max_width_percent", text="Max Width")
    col.prop(settings, "max_height_percent", text="Max Height")


def _draw_node_settings(layout, settings, advanced: bool = False) -> None:
    """Draw the node display settings (colors, labels, and layout elements)."""
    col = layout.column(heading="Nodes")
    col.prop(settings, "show_node_colors", text="Node Colors")
    col.prop(settings, "show_node_outline", text="Node Outline")
    col.prop(settings, "show_socket_indicators", text="Node Sockets")

    layout.separator()
    col = layout.column(heading="Labels")
    col.prop(settings, "show_node_labels", text="Node Labels")
    if settings.show_frames:
        col.prop(settings, "show_frame_labels", text="Frame Labels")

    sub = col.column()
    sub.active = settings.show_node_labels or settings.show_frame_labels
    sub.prop(settings, "compact_node_labels", text="Compact Labels")
    if advanced and settings.compact_node_labels:
        sub.prop(settings, "compact_label_chars_per_word", text="Characters per Word")

    layout.separator()
    col = layout.column(heading="Layout")
    col.prop(settings, "show_frames", text="Frames")
    col.prop(settings, "show_reroutes", text="Reroutes")
    col.prop(settings, "show_zone_fills", text="Zone Fills")

    col.separator()
    col.prop(settings, "show_node_count", text="Node Count")


def _draw_wires_settings(layout, settings, advanced: bool = False) -> None:
    """Draw the wire display options below the Show Wires toggle."""
    col = layout.column()
    col.active = settings.show_wires
    col.prop(settings, "show_wire_color", text="Wire Colors")
    col.prop(settings, "show_dashed_wires", text="Dashed Fields")
    if advanced:
        col.prop(settings, "show_wires_selected", text="Highlight Selections")

    sub = col.column(heading="Curving")
    row = sub.row(align=True, heading="")
    row.prop(settings, "use_custom_noodle_curving", text="")
    sub = row.row(align=True)
    sub.active = settings.use_custom_noodle_curving
    sub.row().prop(settings, "noodle_curving", text="", expand=True)
    col.prop(settings, "wire_thickness", text="Thickness")
    col.prop(settings, "wire_opacity", text="Opacity", slider=True)


def _draw_button_settings(layout, settings) -> None:
    """Draw the minimap action-button toggles and their behavior options."""
    col = layout.column(align=True, heading="Show")
    col.active = settings.use_interactive
    col.prop(settings, "show_list_toggle_button", text="List Toggle")
    col.prop(settings, "show_type_list_menu_button", text="List Options")
    col.separator()
    col.prop(settings, "show_follow_view_button", text="Follow View")
    col.separator()
    col.prop(settings, "show_zoom_buttons", text="Zoom Control")
    col.separator()
    col.prop(settings, "show_frame_all_button", text="Frame All")
    col.prop(settings, "show_frame_view_button", text="Frame View")
    col.prop(settings, "show_frame_selected_button", text="Frame Selected")
    col.separator()
    col.prop(settings, "show_move_button", text="Move Handle")

    layout.separator()
    col = layout.column(heading="Options")
    col.prop(settings, "reserve_button_space", text="Reserve Space")
    col.prop(settings, "use_auto_hide_buttons", text="Auto Hide")
    if settings.use_auto_hide_buttons:
        col.prop(settings, "buttons_hide_delay", text="Delay")


def _draw_type_list_settings(layout, settings, advanced: bool = False) -> None:
    """Draw the node-list settings below the Show Node List toggle."""
    col = layout.column()
    col.active = settings.show_type_list
    col.row().prop(settings, "type_list_position", text="Position", expand=advanced)
    col.prop(settings, "show_filter_chips", text="Filters")
    col.prop(settings, "use_follow_active", text="Scroll to Active")

    sub = col.row()
    sub.active = settings.show_node_colors
    sub.prop(settings, "show_type_colors", text="Type Colors")

    col.prop(settings, "use_group_by_type", text="Group by Type")
    if settings.use_group_by_type:
        col.row().prop(settings, "type_list_sort", text="Sort", expand=advanced)


def _draw_search_settings(layout, settings, advanced: bool = False) -> None:
    """Draw the search-match options below the Search toggle."""
    heading = "Search" if advanced else ""
    col = layout.column(align=True, heading=heading)
    col.prop(settings, "search_exact_match", text="Exact Match")
    col.prop(settings, "search_case_sensitive", text="Case Sensitive")
    col.prop(settings, "search_labels_only", text="Labels Only")


def _draw_theme_settings(layout, settings, advanced: bool = False) -> None:
    """Draw the opacity and background settings for the minimap theme."""
    col = layout.column()
    col.prop(settings, "opacity", text="Opacity")

    row = col.row(heading="Panel")
    row.prop(settings, "use_custom_chrome_background", text="")
    sub = row.row(align=True)
    sub.active = settings.use_custom_chrome_background
    sub.prop(settings, "chrome_background_color", text="")

    row = col.row(heading="View")
    row.prop(settings, "use_custom_viewport_fill", text="")
    sub = row.row(align=True)
    sub.active = settings.use_custom_viewport_fill
    sub.prop(settings, "viewport_fill_color", text="")

    row = col.row(heading="Passepartout")
    row.prop(settings, "use_passepartout", text="")
    sub = row.row(align=True)
    sub.active = settings.use_passepartout
    sub.prop(settings, "passepartout_alpha", text="", slider=True)

    col.prop(settings, "background_type", text="Background")
    col.prop(settings, "use_custom_background", text="Custom Colors")
    if settings.use_custom_background:
        if settings.background_type in {"LINEAR", "VIGNETTE"}:
            col.prop(settings, "high_gradient", text="Gradient High")
            col.prop(settings, "low_gradient", text="Gradient Low")
        else:
            col.prop(settings, "high_gradient", text="Color")

    col.prop(settings, "show_text_shadow", text="Text Outline")
