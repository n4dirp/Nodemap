"""Provide global presets for the minimap settings."""

from bl_operators.presets import AddPresetBase
from bpy.types import Operator

PRESET_SUBDIR = "nodemap"

# Captures the add-on id at preset-save time.
ADDON_ID_DEFINE_SNIPPET = (
    "addon_id = next((ext.module for ext in "
    "bpy.context.preferences.addons "
    "if ext.module.endswith('nodemap')), "
    "'nodemap')"
)


class NODEMAP_OT_preset(AddPresetBase, Operator):
    """Save or remove a minimap preset for the current settings."""

    bl_idname = "nodemap.preset_add"
    bl_label = "Add Nodemap Preset"
    bl_description = "Add or remove a preset"
    preset_menu = "NODEMAP_PT_presets"
    preset_defines = [
        ADDON_ID_DEFINE_SNIPPET,
        "settings = bpy.context.preferences.addons[addon_id].preferences.settings",
    ]
    preset_values = [
        # Layout.
        "settings.dock_mode",
        "settings.corner_position",
        "settings.edge_position",
        "settings.offset_x",
        "settings.offset_y",
        "settings.use_snap_to_borders",
        "settings.show_node_count",
        "settings.show_frames",
        "settings.show_zone_fills",
        "settings.show_node_outline",
        "settings.show_socket_indicators",
        "settings.show_reroutes",
        "settings.show_wires",
        "settings.show_type_list",
        "settings.show_type_colors",
        "settings.use_group_by_type",
        "settings.type_list_sort",
        "settings.type_list_width",
        "settings.type_list_height",
        "settings.type_list_position",
        "settings.search_exact_match",
        "settings.search_case_sensitive",
        "settings.search_labels_only",
        "settings.show_filter_chips",
        "settings.use_follow_active",
        "settings.show_frame_all_button",
        "settings.show_frame_view_button",
        "settings.show_frame_selected_button",
        "settings.show_zoom_buttons",
        "settings.show_list_toggle_button",
        "settings.show_type_list_menu_button",
        "settings.show_follow_view_button",
        "settings.show_move_button",
        "settings.reserve_button_space",
        "settings.use_auto_hide_buttons",
        "settings.buttons_hide_delay",
        "settings.show_node_labels",
        "settings.compact_node_labels",
        "settings.compact_label_chars_per_word",
        "settings.show_frame_labels",
        "settings.minimap_width",
        "settings.minimap_height",
        "settings.minimap_width_with_list",
        "settings.minimap_height_with_list",
        "settings.max_width_percent",
        "settings.max_height_percent",
        # Theme.
        "settings.opacity",
        "settings.use_custom_viewport_fill",
        "settings.viewport_fill_color",
        "settings.use_passepartout",
        "settings.passepartout_alpha",
        "settings.use_custom_background",
        "settings.background_type",
        "settings.high_gradient",
        "settings.low_gradient",
        "settings.use_custom_chrome_background",
        "settings.chrome_background_color",
        "settings.show_text_shadow",
        "settings.show_node_colors",
        "settings.show_wire_color",
        "settings.show_dashed_wires",
        "settings.use_custom_noodle_curving",
        "settings.noodle_curving",
        "settings.wire_thickness",
        "settings.wire_opacity",
        # Navigation.
        "settings.scroll_wheel_mode",
        "settings.left_click_action",
        "settings.right_click_action",
        "settings.left_drag_action",
        "settings.right_drag_action",
        "settings.use_auto_zoom",
        # Options.
        "settings.use_interactive",
        "settings.use_follow_view",
        "settings.show_wires_selected",
        "settings.use_animations",
        "settings.show_by_default",
        "settings.show_header_button",
        "settings.debounce_delay",
    ]
    preset_subdir = PRESET_SUBDIR


classes = (NODEMAP_OT_preset,)
