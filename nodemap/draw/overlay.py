"""Provide minimap rendering in the Node Editor."""

import logging
import time
from typing import Any

import blf
import bpy
import gpu

from .. import __package__ as base_package
from ..core.buttons import _visible_button_ids
from ..core.constants import (
    BORDER_POSITIONS,
    CHROME_OUTLINE_DIM,
    CHROME_SHADOW_COLOR,
    CHROME_SHADOW_DROP,
    CONTENT_PADDING,
    CORNER_POSITIONS,
    FONT_SIZE,
    LIST_MAP_GAP,
    MIN_MAP_WIDTH,
    OUTLINE_WIDTH,
    PANEL_RADIUS_SCALE,
    SNAPSHOT_FALLBACK_SECS,
)
from ..core.helpers import (
    _button_row_inset,
    _expand_bounds_margin,
    _get_minimap_margins,
    _get_safe_bounds,
    _get_tree_snapshot,
    _get_ui_scale,
    clamp_free_rect,
    get_addon_preferences,
)
from ..core.state import (
    MinimapState,
    ResizeHandle,
    _blocking_modal_active,
    _cancel_button_hide_timer,
    _minimap_window_operators,
    _registration_state,
    _schedule_button_hide,
    _schedule_settle,
    _shared_tree_cache,
    _state,
)
from ..core.theme import (
    _alpha_mul,
    _get_node_editor_theme_colors,
    _get_wire_curvature,
)
from ..geo.transforms import (
    _adopt_view_framing,
    _clamp_pan_to_viewport,
    _get_map_content_rect,
    _get_minimap_transform,
    _get_visible_rect,
    _map_duo_size,
    _map_settled_size,
    _min_map_height,
    _refit_framed_view,
)
from . import content_draw
from .batch_build import _ensure_minimap_batches
from .gpu_draw import (
    _draw_dashes,
    _draw_filled_rounded_rect,
    _draw_filled_rounded_rect_clipped,
    _draw_filled_rounded_rect_linear,
    _draw_filled_rounded_rect_vignette,
    _draw_filled_rounded_rect_with_hole,
    _draw_pill,
    _draw_rounded_rect_border,
    _draw_text_with_outline,
)
from .minimap_buttons import (
    _layout_buttons,
    _paint_button_only,
    _paint_buttons,
    _resolve_button_theme,
)
from .scrollbar import _draw_minimap_scrollbars, _scrollbar_corner_margin
from .tree_compile import (
    _debounced_compile,
    _is_bounds_stable_diff,
    _is_move_only_diff,
)
from .type_list import _draw_type_list, _ensure_type_list_cache, _step_list_width

logger = logging.getLogger(base_package)


def _early_exit(context, space, state: MinimapState) -> bool:
    """Return True if the minimap should not be drawn."""
    if space is None:
        return True
    if space.type != "NODE_EDITOR":
        return True
    if not space.overlay.show_overlays:
        return True
    if not state.enabled:
        return True
    addon = get_addon_preferences(context)
    if not addon:
        return True
    return False


def _dock_to_border(
    corner: str,
    safe_x_min: float,
    safe_y_min: float,
    safe_x_max: float,
    safe_y_max: float,
    map_w: float,
    map_h: float,
    x_margin: float,
    y_margin: float,
    margin: float,
) -> tuple[float, float]:
    """Compute the minimap origin for a border dock, centered on the free axis."""
    center_x = (safe_x_min + safe_x_max) / 2.0
    center_y = (safe_y_min + safe_y_max) / 2.0
    match corner:
        case "TOP_BORDER":
            return center_x - map_w / 2.0, safe_y_max - map_h - y_margin
        case "BOTTOM_BORDER":
            return center_x - map_w / 2.0, safe_y_min + y_margin
        case "LEFT_BORDER":
            return safe_x_min + x_margin, center_y - map_h / 2.0
        case "RIGHT_BORDER":
            return safe_x_max - map_w - x_margin, center_y - map_h / 2.0
        case _:
            return 0.0, 0.0


def _compute_minimap_rect(
    settings,
    ui_scale,
    space,
    region,
    corner,
    state: MinimapState,
    panel_size: tuple[float, float] | None = None,
) -> tuple[float, float, float, float, float, float] | None:
    """Compute the minimap rectangle position and dimensions.

    *panel_size* overrides the frame's size pair, so the type list can reserve
    space against the panel that will actually be drawn.
    """
    safe_x_min, safe_y_min, safe_x_max, safe_y_max = _get_safe_bounds(bpy.context.area, region)
    safe_width = safe_x_max - safe_x_min
    safe_height = safe_y_max - safe_y_min

    x_margin, y_margin, margin = _get_minimap_margins(space, corner, ui_scale)

    # Dual size pairs: the with-list pair grows the panel while the type
    # list is open, easing with the list open/close animation. Still capped
    # to % of safe region (accounting for margins).
    map_w, map_h = panel_size if panel_size is not None else _map_duo_size(state, settings, ui_scale)
    max_width_pct = settings.max_width_percent / 100.0
    max_height_pct = settings.max_height_percent / 100.0
    max_w = (safe_width - x_margin) * max_width_pct
    max_h = (safe_height - y_margin - margin) * max_height_pct
    map_w = min(map_w, max_w)
    # A top-placed type list needs a taller panel than the plain minimum so its
    # toolbar and first row stay clear of the minimap buttons below.
    map_h = min(max(map_h, _min_map_height(settings, ui_scale, map_w, map_h)), max_h)

    padding = CONTENT_PADDING * ui_scale

    if corner in CORNER_POSITIONS:
        match corner:
            case "TOP_RIGHT":
                map_x = safe_x_max - map_w - x_margin
                map_y = safe_y_max - map_h - y_margin
            case "TOP_LEFT":
                map_x = safe_x_min + x_margin
                map_y = safe_y_max - map_h - y_margin
            case "BOTTOM_RIGHT":
                map_x = safe_x_max - map_w - x_margin
                map_y = safe_y_min + y_margin
            case "BOTTOM_LEFT":
                map_x = safe_x_min + x_margin
                map_y = safe_y_min + y_margin
    elif corner in BORDER_POSITIONS:
        map_x, map_y = _dock_to_border(
            corner, safe_x_min, safe_y_min, safe_x_max, safe_y_max, map_w, map_h, x_margin, y_margin, margin
        )
    else:
        # FREE: apply the persisted offset, then clamp the origin so the map
        # stops cleanly at the safe insets instead of being squeezed past the
        # borders and eventually disappearing.
        map_x = safe_x_min + x_margin + settings.offset_x * ui_scale
        map_y = safe_y_min + y_margin + settings.offset_y * ui_scale
        map_x, map_y = clamp_free_rect(
            map_x, map_y, map_w, map_h, (safe_x_min, safe_y_min, safe_x_max, safe_y_max), x_margin, y_margin, margin
        )
        # Enforce edge margins on the origin (clamp_free_rect collapses when
        # the map is wider than the safe area, pushing the origin outside the
        # left/bottom margin), then clamp dimensions to the remaining space.
        map_x = round(max(map_x, float(safe_x_min) + x_margin))
        map_w = round(min(map_w, float(safe_x_max) - map_x - x_margin))
        map_y = round(max(map_y, float(safe_y_min) + margin))
        map_h = round(min(map_h, float(safe_y_max) - map_y - y_margin))

        min_dim_width = MIN_MAP_WIDTH * ui_scale
        min_dim_height = _min_map_height(settings, ui_scale, map_w, map_h)
        if map_w < min_dim_width or map_h < min_dim_height:
            state.view.rect = (0.0, 0.0, 0.0, 0.0)
            return None

        return map_x, map_y, map_w, map_h, padding, y_margin

    # General edge-aware clamp into safe bounds so a docked minimap never
    # spills outside the drawable region or under the header edge.
    docks_bottom = corner in ("BOTTOM_RIGHT", "BOTTOM_LEFT", "BOTTOM_BORDER")
    top_margin = margin if docks_bottom else y_margin
    bottom_margin = y_margin if docks_bottom else margin
    map_x = round(max(map_x, float(safe_x_min) + x_margin))
    map_w = round(min(map_w, float(safe_x_max) - map_x - x_margin))
    map_y = round(max(map_y, float(safe_y_min) + bottom_margin))
    map_h = round(min(map_h, float(safe_y_max) - map_y - top_margin))

    # Only bail if the minimap would be too small to be useful
    min_dim_width = MIN_MAP_WIDTH * ui_scale
    min_dim_height = _min_map_height(settings, ui_scale, map_w, map_h)
    if map_w < min_dim_width or map_h < min_dim_height:
        state.view.rect = (0.0, 0.0, 0.0, 0.0)
        return None

    return map_x, map_y, map_w, map_h, padding, y_margin


def _snap_sides_for(position: str) -> frozenset[str]:
    """Return the map border sides facing the given dock *position*.

    Edges map to a single side, corners to the two adjacent sides, and free
    positioning to no sides.
    """
    corners = {
        "TOP_LEFT": frozenset({"top", "left"}),
        "TOP_RIGHT": frozenset({"top", "right"}),
        "BOTTOM_LEFT": frozenset({"bottom", "left"}),
        "BOTTOM_RIGHT": frozenset({"bottom", "right"}),
    }
    edges = {
        "TOP_BORDER": frozenset({"top"}),
        "BOTTOM_BORDER": frozenset({"bottom"}),
        "LEFT_BORDER": frozenset({"left"}),
        "RIGHT_BORDER": frozenset({"right"}),
    }
    return corners.get(position, edges.get(position, frozenset()))


def _setup_scissor(
    map_x: float, map_y: float, map_w: float, map_h: float
) -> tuple[bool, bool, tuple[int, int, int, int]]:
    """Enable scissor test to clip content to the node content area.

    ``map_*`` is the content rect (the same one ``_draw_content_outline``
    strokes), not the whole panel, so nodes, wires, and the viewport marker
    never bleed into the chrome zones. Return ``(success, was_active,
    old_rect)`` for restoring later.
    """
    if map_w <= 2.0 or map_h <= 2.0:
        # Degenerate content rect: leave the test alone rather than clipping
        # everything away.
        return False, False, (0, 0, 0, 0)

    scissor_saved = (False, (0, 0, 0, 0))
    try:
        scissor_was_active = gpu.state.scissor_test_get()
        scissor_saved = (scissor_was_active, gpu.state.scissor_get() if scissor_was_active else (0, 0, 0, 0))
    except Exception:
        pass

    try:
        # Set rect first — scissor_set marks framebuffer dirty on OpenGL,
        # ensuring the subsequent scissor_test_set flush takes effect.
        gpu.state.scissor_set(int(map_x + 1), int(map_y + 1), int(map_w - 2), int(map_h - 2))
        gpu.state.scissor_test_set(True)
        scissor_was_active, scissor_old_rect = scissor_saved
        return True, scissor_was_active, scissor_old_rect
    except Exception:
        return False, False, (0, 0, 0, 0)


def _teardown_scissor(saved_state: tuple[bool, bool, tuple[int, int, int, int]]) -> None:
    """Restore scissor test to its original state before _setup_scissor.

    Workaround for Blender bugs #113310 / #139646: scissor_set marks the
    framebuffer dirty — call it *before* scissor_test_set so the state
    flush actually reaches the GL driver on OpenGL.
    """
    scissor_success, scissor_was_active, scissor_old_rect = saved_state
    if not scissor_success:
        return
    try:
        if scissor_was_active:
            gpu.state.scissor_set(
                int(scissor_old_rect[0]), int(scissor_old_rect[1]), int(scissor_old_rect[2]), int(scissor_old_rect[3])
            )
            gpu.state.scissor_test_set(True)
        else:
            gpu.state.scissor_set(0, 0, 65535, 65535)
            gpu.state.scissor_test_set(False)
    except Exception:
        try:
            gpu.state.scissor_set(0, 0, 65535, 65535)
            gpu.state.scissor_test_set(False)
        except Exception:
            pass


def _clamped_map_content_rect(
    state: MinimapState, map_x: float, map_y: float, map_w: float, map_h: float
) -> tuple[float, float, float, float]:
    """Return the node content rect clipped to the panel bounds."""
    content_x, content_y, content_w, content_h = _get_map_content_rect(state)
    inner_x = max(content_x, map_x)
    inner_y = max(content_y, map_y)
    inner_w = min(content_x + content_w, map_x + map_w) - inner_x
    inner_h = min(content_y + content_h, map_y + map_h) - inner_y
    return inner_x, inner_y, inner_w, inner_h


def _draw_minimap_background(
    content_rect: tuple[float, float, float, float],
    colors: dict,
    master_alpha: float,
    panel_roundness: float,
    settings: Any,
    mvp: Any = None,
) -> None:
    """Fill the node content area with the configured backdrop."""

    bg_color = _alpha_mul(colors["background"], master_alpha)
    bg_low_color = _alpha_mul(colors["background_low"], master_alpha)

    inner_x, inner_y, inner_w, inner_h = content_rect
    if inner_w <= 0 or inner_h <= 0:
        return
    if settings.background_type == "LINEAR":
        _draw_filled_rounded_rect_linear(
            inner_x, inner_y, inner_w, inner_h, panel_roundness, bg_color, bg_low_color, mvp=mvp
        )
    elif settings.background_type == "VIGNETTE":
        _draw_filled_rounded_rect_vignette(
            inner_x, inner_y, inner_w, inner_h, panel_roundness, bg_color, bg_low_color, mvp=mvp
        )
    else:
        _draw_filled_rounded_rect(
            inner_x, inner_y, inner_w, inner_h, panel_roundness * PANEL_RADIUS_SCALE, bg_color, mvp=mvp
        )


def _draw_chrome_background(
    content_rect: tuple[float, float, float, float],
    map_x: float,
    map_y: float,
    map_w: float,
    map_h: float,
    colors: dict,
    master_alpha: float,
    panel_roundness: float,
    mvp: Any = None,
) -> None:
    """Fill the chrome zones, leaving the node content area uncovered."""
    inner_x, inner_y, inner_w, inner_h = content_rect
    fill_color = _alpha_mul(colors["chrome_background"], master_alpha)
    # The outer radius matches the backdrop's, so the chrome covers the panel
    # silhouette instead of cutting tighter corners inside it.
    outer_radius = panel_roundness * PANEL_RADIUS_SCALE
    if inner_w > 0 and inner_h > 0:
        _draw_filled_rounded_rect_with_hole(
            map_x,
            map_y,
            map_w,
            map_h,
            outer_radius,
            inner_x,
            inner_y,
            inner_w,
            inner_h,
            min(panel_roundness, inner_w / 2, inner_h / 2),
            fill_color,
            mvp=mvp,
        )
    else:
        _draw_filled_rounded_rect(map_x, map_y, map_w, map_h, outer_radius, fill_color, mvp=mvp)


def _draw_content_outline(
    content_rect: tuple[float, float, float, float],
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    panel_roundness: float,
    focused: bool,
    mvp: Any = None,
) -> None:
    """Outline the node content area against the surrounding chrome.

    The stroke draws at full strength while the cursor works over the map area
    and drops to the shared dim factor otherwise.
    """
    inner_x, inner_y, inner_w, inner_h = content_rect
    if inner_w <= 0 or inner_h <= 0:
        return
    radius = min(panel_roundness, inner_w / 2.0, inner_h / 2.0)
    # Drop shadow under the framed content, matching the list-zone chrome. It
    # paints first so the outline sits on top of it.
    shadow_drop = round(CHROME_SHADOW_DROP * ui_scale)
    if shadow_drop > 0:
        _draw_filled_rounded_rect(
            inner_x + radius,
            inner_y - shadow_drop,
            inner_w - 2 * radius,
            shadow_drop,
            0,
            _alpha_mul(CHROME_SHADOW_COLOR, master_alpha),
            mvp=mvp,
        )
    border_color = _alpha_mul(colors["background_border"], master_alpha)
    if not focused:
        border_color = _alpha_mul(border_color, CHROME_OUTLINE_DIM)
    _draw_rounded_rect_border(
        inner_x, inner_y, inner_w, inner_h, radius, border_color, OUTLINE_WIDTH * ui_scale, mvp=mvp
    )


def _draw_moving_panel(
    map_x: float,
    map_y: float,
    map_w: float,
    map_h: float,
    panel_roundness: float,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    mvp: Any = None,
) -> None:
    """Draw the darkened panel fill and thin border shown while moving or resizing."""
    border_width = 1.5 * ui_scale
    border_color = _alpha_mul(colors["background_border"], master_alpha)
    _draw_filled_rounded_rect(
        map_x, map_y, map_w, map_h, panel_roundness * PANEL_RADIUS_SCALE, (0, 0, 0, 0.4 * master_alpha), mvp=mvp
    )
    _draw_rounded_rect_border(map_x, map_y, map_w, map_h, panel_roundness, border_color, border_width, mvp=mvp)


def _draw_edge_bars(
    map_x: float,
    map_y: float,
    map_w: float,
    map_h: float,
    side_colors: dict[str, tuple],
    ui_scale: float,
    mvp: Any = None,
) -> None:
    """Draw full-edge indicator bars on the given sides."""
    if not side_colors:
        return

    thickness = 1.5 * ui_scale
    margin = CONTENT_PADDING * ui_scale
    inset = 0.5 * ui_scale

    # Pre-compute all repeated edge coordinates once
    x_margin = map_x + margin
    y_margin = map_y + margin
    w_bar = map_w - 2.0 * margin
    h_bar = map_h - 2.0 * margin
    x_right = map_x + map_w - inset - thickness
    y_top = map_y + map_h - inset - thickness

    # (x, y, w, h) for each side; only drawn when color is present
    edges: dict[str, tuple[float, float, float, float]] = {
        "top": (x_margin, y_top, w_bar, thickness),
        "bottom": (x_margin, map_y, w_bar, thickness),
        "left": (map_x, y_margin, thickness, h_bar),
        "right": (x_right, y_margin, thickness, h_bar),
    }

    for side, rect in edges.items():
        if (fill_color := side_colors.get(side)) is not None:
            _draw_filled_rounded_rect(*rect, 0, fill_color, mvp=mvp)


def _draw_moving_border(
    map_x,
    map_y,
    map_w,
    map_h,
    panel_roundness,
    colors,
    master_alpha,
    ui_scale,
    moving,
    snapped,
    hovered_minimap,
    position,
    mvp: Any = None,
) -> None:
    border_color = _alpha_mul(colors["background_border"], master_alpha)

    if moving:
        _draw_moving_panel(map_x, map_y, map_w, map_h, panel_roundness, colors, master_alpha, ui_scale, mvp=mvp)
    else:
        if not hovered_minimap:
            border_color = _alpha_mul(border_color, CHROME_OUTLINE_DIM * master_alpha)
        _draw_rounded_rect_border(
            map_x, map_y, map_w, map_h, panel_roundness, border_color, OUTLINE_WIDTH * ui_scale, mvp=mvp
        )

    if snapped and (snap_sides := _snap_sides_for(position)):
        snap_color = _alpha_mul(colors["regular_selected"], master_alpha)
        _draw_edge_bars(map_x, map_y, map_w, map_h, {side: snap_color for side in snap_sides}, ui_scale, mvp=mvp)


def _draw_resize_handles(
    map_x: float,
    map_y: float,
    map_w: float,
    map_h: float,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    panel_roundness: float,
    state: MinimapState,
    mvp: Any = None,
) -> None:
    """Draw full-edge resize indicators, colored orange when the percentage cap is active."""
    resize_handle = state.interaction.resize_active
    if not resize_handle:
        return

    width_clamped = state.view.width_clamped
    height_clamped = state.view.height_clamped

    color_base = _alpha_mul(colors["regular_text_selected"], 0.5 * master_alpha)
    color_warn = _alpha_mul(colors["regular_selected"], master_alpha)
    thickness = 2.0 * ui_scale

    if resize_handle == ResizeHandle.LIST:
        _draw_filled_rounded_rect(
            map_x, map_y, map_w, map_h, panel_roundness * PANEL_RADIUS_SCALE, (0, 0, 0, 0.2 * master_alpha), mvp=mvp
        )

        list_state = state.list
        zone_rect = list_state.list_zone_rect

        if not zone_rect or not state.view.rect:
            return

        zone_x, zone_y, zone_w, zone_h = zone_rect
        fill_color = color_warn if list_state.width_clamped else color_base

        half_scale = ui_scale / 2.0
        half_handle = thickness / 2.0

        if list_state.list_placement == "TOP":
            x, y = zone_x, round(zone_y - LIST_MAP_GAP * ui_scale * half_scale - half_handle)
            w, h = zone_w, thickness
        else:  # LEFT
            view = state.view
            zone_right = view.rect[0] + view.inner_padding + list_state.list_width
            x, y = round(zone_right + LIST_MAP_GAP * ui_scale * half_scale - half_handle), zone_y
            w, h = thickness, zone_h

        _draw_pill(x, y, w, h, fill_color, mvp=mvp)
        return

    # Same fill and border as the moving indicator
    _draw_moving_panel(map_x, map_y, map_w, map_h, panel_roundness, colors, master_alpha, ui_scale, mvp=mvp)

    # Determine which edges to highlight
    width_side = height_side = None
    if resize_handle in (ResizeHandle.LEFT, ResizeHandle.TOP_LEFT, ResizeHandle.BOTTOM_LEFT):
        width_side = "left"
    elif resize_handle in (ResizeHandle.RIGHT, ResizeHandle.TOP_RIGHT, ResizeHandle.BOTTOM_RIGHT):
        width_side = "right"
    if resize_handle in (ResizeHandle.TOP, ResizeHandle.TOP_LEFT, ResizeHandle.TOP_RIGHT):
        height_side = "top"
    elif resize_handle in (ResizeHandle.BOTTOM, ResizeHandle.BOTTOM_LEFT, ResizeHandle.BOTTOM_RIGHT):
        height_side = "bottom"

    active_sides = {}
    if width_side:
        active_sides[width_side] = color_warn if width_clamped else color_base
    if height_side:
        active_sides[height_side] = color_warn if height_clamped else color_base

    _draw_edge_bars(map_x, map_y, map_w, map_h, active_sides, ui_scale, mvp=mvp)


def _draw_viewport_overlay(
    settings,
    space,
    region,
    map_x: float,
    map_y: float,
    map_w: float,
    map_h: float,
    map_anchor_x: float,
    map_anchor_y: float,
    scale: float,
    tree_center_x: float,
    tree_center_y: float,
    colors: dict,
    master_alpha: float,
    panel_roundness: float,
    ui_scale: float,
    scissor_active: bool,
    state: MinimapState | None = None,
    visible: tuple[float, float, float, float] | None = None,
    mvp: Any = None,
) -> None:
    """Draw the viewport rect outline and optional darkened overlay."""
    if visible is None:
        visible = _get_visible_rect(space, region)
    if not visible:
        return

    view_x = round(map_anchor_x + (visible[0] - tree_center_x) * scale)
    view_y = round(map_anchor_y + (visible[1] - tree_center_y) * scale)
    view_w = round(max((visible[2] - visible[0]) * scale, 1.0))
    view_h = round(max((visible[3] - visible[1]) * scale, 1.0))

    view_left = max(view_x, map_x)
    view_bottom = max(view_y, map_y)
    view_right = min(view_x + view_w, map_x + map_w)
    view_top = min(view_y + view_h, map_y + map_h)

    node_roundness = colors["node_roundness"] * ui_scale
    hole_width = view_right - view_left
    hole_height = view_top - view_bottom

    # Darkened overlay
    if settings.use_passepartout:
        background = colors["background"]
        overlay_color = (background[0], background[1], background[2], settings.passepartout_alpha)
        overlay = _alpha_mul(overlay_color, master_alpha)

        scissor_temporarily_disabled = scissor_active
        if scissor_temporarily_disabled:
            gpu.state.scissor_test_set(False)

        try:
            if hole_width > 0 and hole_height > 0:
                _draw_filled_rounded_rect_with_hole(
                    map_x,
                    map_y,
                    map_w,
                    map_h,
                    panel_roundness * PANEL_RADIUS_SCALE,
                    view_left,
                    view_bottom,
                    hole_width,
                    hole_height,
                    0,
                    overlay,
                    mvp=mvp,
                )
            else:
                _draw_filled_rounded_rect(
                    map_x, map_y, map_w, map_h, panel_roundness * PANEL_RADIUS_SCALE, overlay, mvp=mvp
                )
        finally:
            if scissor_temporarily_disabled:
                gpu.state.scissor_test_set(True)

    # Outline the viewport extent when it overlaps the minimap
    if hole_width > 0 and hole_height > 0:
        outline_color = _alpha_mul(colors["active_view_color"], master_alpha)
        border_width = 1.5 * ui_scale

        _draw_rounded_rect_border(view_x, view_y, view_w, view_h, node_roundness, outline_color, border_width, mvp=mvp)


def _node_count_text(node_count: int, selected_count: int, matched_count: int | None = None) -> str:
    """Return the corner status text.

    The total on its own, ``selected / total`` when a node is selected, and
    the filter match count in parentheses while a search or quick filter keeps
    a subset of the nodes (e.g. ``3 / 40 (12)``).
    """
    if selected_count > 0:
        text = f"{selected_count} / {node_count}"
    else:
        text = str(node_count)
    if matched_count is not None:
        text = f"{text} ({matched_count})"
    return text


def _draw_node_count(
    settings,
    node_count: int,
    selected_count: int,
    matched_count: int | None,
    map_x: float,
    map_y: float,
    map_w: float,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
) -> None:
    """Draw the node count text in the bottom-right corner of the minimap."""
    if not settings.show_node_count:
        return

    info_text = _node_count_text(node_count, selected_count, matched_count)
    font_id = 0
    font_size = int(FONT_SIZE * ui_scale)
    blf.size(font_id, font_size)
    text_w, _ = blf.dimensions(font_id, info_text)
    # Stay clear of both scrollbars, including their thicker hover state.
    margin = _scrollbar_corner_margin(ui_scale)
    text_x = round(map_x + map_w - text_w - margin)
    text_y = round(map_y + margin)

    text_color = _alpha_mul(colors["node_text"], master_alpha)

    _draw_text_with_outline(font_id, info_text, text_x, text_y, text_color, font_size, settings.show_text_shadow)


def _draw_marquee(
    state: MinimapState,
    map_x: float,
    map_y: float,
    map_w: float,
    map_h: float,
    panel_roundness: float,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    mvp: Any = None,
) -> None:
    """Draw the frame-region marquee rectangle while it is being dragged."""
    start = state.interaction.marquee_start
    end = state.interaction.marquee_end
    if not state.interaction.marquee_active or start is None or end is None:
        return
    rect_x = min(start[0], end[0])
    rect_y = min(start[1], end[1])
    rect_w = abs(end[0] - start[0])
    rect_h = abs(end[1] - start[1])
    if rect_w < 1 or rect_h < 1:
        return
    base_color = colors["active_view_color"]
    fill_color = _alpha_mul(base_color, 0.02 * master_alpha)
    border_color = _alpha_mul(base_color, master_alpha)
    border_width = 0.5 * ui_scale

    _draw_filled_rounded_rect_clipped(
        rect_x, rect_y, rect_w, rect_h, 0.0, fill_color, map_x, map_y, map_w, map_h, panel_roundness, mvp=mvp
    )
    _draw_rounded_rect_border(rect_x, rect_y, rect_w, rect_h, 0.0, _alpha_mul(border_color, 0.2), border_width, mvp=mvp)

    points = [
        (rect_x, rect_y, 0.0),
        (rect_x + rect_w - 1, rect_y, 0.0),
        (rect_x + rect_w - 1, rect_y + rect_h - 1, 0.0),
        (rect_x, rect_y + rect_h - 1, 0.0),
        (rect_x, rect_y, 0.0),
    ]

    _draw_dashes(
        points,
        4.0 * ui_scale,
        4.0 * ui_scale,
        border_color,
        line_width=border_width,
        mvp=mvp,
    )


def _minimap_has_focus(state: MinimapState) -> bool:
    """Return True while the minimap owns the pointer or an active interaction.

    The button chrome stays visible while the cursor is over the minimap
    (including its type-list zone) or an interaction is running.
    """
    interaction = state.interaction
    list_state = state.list
    return (
        interaction.hovered_minimap
        or interaction.pressed
        or interaction.marquee_active
        or interaction.resize_active is not None
        or state.view.moving
        or state.view.scrollbar.dragging
        or state.view.h_scrollbar.dragging
        or list_state.search_focused
        or list_state.dragging_width is not None
        or list_state.scrollbar.dragging
        or list_state.h_scrollbar.dragging
    )


def _map_content_has_focus(state: MinimapState) -> bool:
    """Return True while the cursor works over the node map area.

    Covers a hover inside the content rect plus the map gestures that run there
    (pan, marquee, resize, scrollbar drags), so the content outline stays lit
    while one of them is in flight. Panel-level interactions such as the move
    grip do not count: they never touch the map.
    """
    interaction = state.interaction
    view = state.view
    return (
        interaction.hovered_map_content
        or interaction.map_gesture_active
        or interaction.marquee_active
        or interaction.resize_active is not None
        or view.scrollbar.dragging
        or view.h_scrollbar.dragging
    )


def _sync_button_auto_hide(settings, state: MinimapState, area_ptr: int | None) -> None:
    """Show buttons while focused, scheduling an auto-hide after focus is lost.

    With the preference off this restores the buttons and drops any pending
    hide, so toggling the option never leaves them stuck hidden.
    """
    auto_hide = bool(getattr(settings, "use_auto_hide_buttons", False))
    if not auto_hide or _minimap_has_focus(state):
        if state.buttons.auto_hidden or state.buttons.hide_timer is not None:
            _cancel_button_hide_timer(state)
            state.buttons.auto_hidden = False
        return
    if not state.buttons.auto_hidden and state.buttons.hide_timer is None:
        _schedule_button_hide(state, area_ptr, float(getattr(settings, "buttons_hide_delay", 0.4)))


def _read_tree_snapshot(shared, node_tree, include_selection: bool, include_labels: bool, include_color: bool):
    """Return the snapshot for this frame, re-reading the tree only when it can differ.

    The snapshot walks every node and link, so redraws that follow no file change
    reuse the previous result. A depsgraph update sets the dirty flag; the
    fallback window bounds how long a missed change event can go unnoticed. The
    display flags are part of the key, since toggling them changes which slots
    the snapshot covers.
    """
    key = (include_selection, include_labels, include_color)
    now = time.perf_counter()
    cached = shared.snapshot
    if (
        cached is None
        or shared.snapshot_dirty
        or shared.snapshot_key != key
        or now - shared.snapshot_ts >= SNAPSHOT_FALLBACK_SECS
    ):
        cached = _get_tree_snapshot(node_tree, include_selection, include_labels, include_color)
        shared.snapshot = cached
        shared.snapshot_key = key
        shared.snapshot_dirty = False
        shared.snapshot_ts = now
    return cached


def _make_settle_flush(
    shared,
    node_tree,
    colors,
    settings,
    master_alpha,
    ui_scale,
    include_selection,
    include_labels,
    include_color,
):
    """Return a flush that re-reads the tree and compiles it on the settle timer.

    Reading at fire time keeps the compile on the gesture's final state instead
    of the snapshot captured when the timer was armed; the draw's snapshot cache
    makes the read free when nothing changed since the last redraw.
    """

    def _flush() -> None:
        try:
            node_tree.nodes
        except (AttributeError, ReferenceError):
            return
        fingerprint = _read_tree_snapshot(
            shared,
            node_tree,
            include_selection,
            include_labels,
            include_color,
        )[0]
        _debounced_compile(
            shared,
            node_tree,
            colors,
            settings,
            master_alpha,
            ui_scale,
            fingerprint,
        )

    return _flush


def draw_minimap() -> None:
    """Orchestrate minimap drawing in the Node Editor."""
    context = bpy.context
    space = context.space_data
    region = context.region

    state = _state()
    if _early_exit(context, space, state):
        show_overlays = space.overlay.show_overlays if space else "?"
        enabled = state.enabled
        logger.trace("draw_minimap: early exit (type=%s overlays=%s enabled=%s)", space.type, show_overlays, enabled)
        return

    settings = get_addon_preferences(context).settings

    # Defer auto-launch until registration is fully complete
    # to avoid invoking the modal with a stale context.
    if not _registration_state["done"]:
        logger.debug("draw_minimap: registration not done, skipping auto-launch")
    else:
        # Auto-start modal operator for pan/zoom interaction (one per window)
        win = context.window
        window_ptr = win.as_pointer() if win else 0
        has_modal = window_ptr in _minimap_window_operators if win else False

        if settings.use_interactive:
            if win and not has_modal:
                logger.debug("draw_minimap: invoking nodemap.navigate for window %d", window_ptr)
                try:
                    bpy.ops.nodemap.navigate("INVOKE_DEFAULT")
                    logger.debug("draw_minimap: nodemap.navigate invoked successfully")
                except RuntimeError as e:
                    logger.debug("draw_minimap: nodemap.navigate failed: %s", e)
            elif not win:
                logger.debug("draw_minimap: cannot invoke — context.window is None")

    node_tree = space.edit_tree
    if not node_tree or not node_tree.nodes or len(node_tree.nodes) == 0:
        return

    # Compile state (tree data, fingerprint, settle timer) is shared by all
    # areas showing the same node tree, so each tree compiles once instead
    # of once per minimap. GPU batches below stay per-area.
    try:
        tree_ptr = node_tree.as_pointer()
    except ReferenceError:
        return
    shared = _shared_tree_cache(tree_ptr)
    state.shared = shared

    # Cache the editor viewport rect once for this frame; reused by the
    # transform/clamp logic and the viewport overlay draws below.
    visible = _get_visible_rect(space, region)
    # The In View chip filters against the editor viewport, not the minimap's
    # own framing, so publish the rect the list key and filter consume.
    state.list.view_rect = visible

    show_borders = settings.show_node_outline
    # The corner status text reports selected nodes, the Selected chip reads the
    # same flags, and the type list paints selected rows and header tints from
    # compiled metadata, so all of them need selection in the fingerprint or the
    # counts and highlights can go stale.
    include_selection = (
        show_borders or settings.show_wires_selected or settings.show_node_count or settings.show_type_list
    )
    # Label and color slots are only consumed when the minimap paints them;
    # gate their per-node reads on the same display settings the compile uses.
    include_labels = (
        settings.show_node_labels
        or settings.show_frame_labels
        or bool(settings.show_type_list and settings.use_interactive)
    )
    include_color = settings.show_node_colors
    # A node gesture (move, add, link, resize, select) keeps a modal operator
    # alive for its whole duration. Reuse the last snapshot while one runs so
    # the O(nodes + links) walk and the compile it would schedule stay off the
    # drag path; the settle flush reads the final state once the gesture ends.
    interaction_active = _blocking_modal_active()
    if interaction_active and shared.snapshot is not None:
        current_fingerprint, raw_bounds, node_count, selected_bounds, selected_count = shared.snapshot
    else:
        current_fingerprint, raw_bounds, node_count, selected_bounds, selected_count = _read_tree_snapshot(
            shared, node_tree, include_selection, include_labels, include_color
        )
    if raw_bounds[2] - raw_bounds[0] <= 0 or raw_bounds[3] - raw_bounds[1] <= 0:
        return

    # Cache snapshot results on state so framing functions can reuse them
    # instead of re-scanning the node tree.
    state.view.raw_tree_bounds = raw_bounds
    state.view.snapshot_selected_bounds = selected_bounds

    ui_scale = _get_ui_scale()
    colors = _get_node_editor_theme_colors()
    master_alpha = settings.opacity
    corner = settings.current_position

    # An interaction that moved the view since the last frame becomes the new
    # framing target, then the type-list extent advances against the panel size
    # the toggle is heading to, so the placement, the reserve, and the content
    # rect are already right on this frame instead of one redraw later.
    _adopt_view_framing(state)
    panel_w, panel_h = _map_settled_size(state, settings, ui_scale)
    # The settled pair is the configured size; the editor area may be smaller
    # than that (window split, area resize). Clamp it to the drawable bounds
    # first so the list reserves against the panel that will actually be drawn
    # and can never cover the node area. Shrinking the area is a transient
    # layout clamp: the preference keeps the configured size, so growing the
    # area back restores it.
    settled_rect = _compute_minimap_rect(
        settings, ui_scale, space, region, corner, state, panel_size=(panel_w, panel_h)
    )
    if settled_rect is not None:
        panel_w, panel_h = settled_rect[2], settled_rect[3]
    _step_list_width(state, settings, panel_w, panel_h, ui_scale)

    rect = _compute_minimap_rect(settings, ui_scale, space, region, corner, state)
    if rect is None:
        return
    map_x, map_y, map_w, map_h, padding, y_margin = rect

    bounds_frozen = (
        shared.fingerprint is not None
        and shared.fingerprint != current_fingerprint
        and _is_bounds_stable_diff(shared.fingerprint, current_fingerprint)
    )
    # Resolve button auto-hide before the content rect so the reserve and the
    # painted chrome agree on the same frame: hiding the buttons collapses the
    # reserved strip, and restoring them brings it back.
    try:
        area_ptr = context.area.as_pointer()
    except (AttributeError, ReferenceError):
        area_ptr = None
    _sync_button_auto_hide(settings, state, area_ptr)

    state.view.rect = (map_x, map_y, map_w, map_h)
    state.view.outer_margin = y_margin
    state.view.inner_padding = padding
    state.view.button_inset = _button_row_inset(
        settings, ui_scale, state.buttons.auto_hidden, state.list.list_placement, state.list.list_width
    )

    # Freeze framing while a bounds-stable diff is pending settle: hold the
    # tree bounds so the map scale/pivot does not creep live during a drag
    # (a grab also flips the active/selection slots), keeping auto-bounds,
    # nodes, and wires uniform on the settle frame instead.
    # When auto-zoom is disabled, keep the frozen framing so moving, adding,
    # or removing nodes never changes the map scale; explicit frame actions
    # still reframe. Initialize once so the first draw has valid bounds.
    # Expand only after the geometry above is committed: the margin scales with
    # the content height, so reading the previous frame's content rect would
    # pair these bounds with a stale content size, and the re-fit below would
    # bake that mismatch into the view for as long as the framing lasts.
    use_auto_zoom = getattr(settings, "use_auto_zoom", True)
    current_bounds = state.view.tree_bounds
    bounds_uninitialized = (current_bounds[2] - current_bounds[0] <= 0) or (current_bounds[3] - current_bounds[1] <= 0)
    if not bounds_frozen and (use_auto_zoom or bounds_uninitialized):
        # Use the content rect height so the margin matches the drawable area.
        # The button inset makes the content rect shorter than the panel.
        _cl, _cb, _cw, content_h = _get_map_content_rect(state)
        bounds = _expand_bounds_margin(raw_bounds, ui_scale, content_h + 2 * padding, padding)
        state.view.tree_bounds = bounds

    # Per-tree view persistence: the framed world rect is saved per tree, so a
    # revisit shows the same region whatever the panel and list sizes are.
    if tree_ptr is not None and state.last_tree_ptr != tree_ptr:
        if state.last_tree_ptr is not None:
            # Type-list expansion/search are not meaningful across trees: clear them
            # so a group expanded in the previous material cannot leak its guide line
            # into this tree.
            state.list.expanded.clear()
            state.list.scroll = 0.0
            state.list.h_scroll = 0.0
            state.list.search_query = ""
            state.list.search_cursor = 0
            # Every batch belongs to the tree being left — nodes, wires,
            # markers, and the list rows alike — and the bake cannot refill them
            # while the new tree's compile is pending, so nothing may be left
            # behind to paint under this tree's framing.
            state.cache.invalidate_batches_only()
            # Hover, marquee, type highlight, and the match count are per tree
            # too: carried over they would read as part of this one until the
            # compile lands and republishes them.
            state.interaction.hovered_node_id = None
            state.interaction.marquee_active = False
            state.interaction.marquee_start = None
            state.interaction.marquee_end = None
            state.list.hovered_type_label = None
            state.list.matched_count = None
            # Save the framing for the tree being left: the rect, and the flag
            # that says whether it tracks the tree bounds.
            if state.view.framed_rect is not None:
                state.tree_views[state.last_tree_ptr] = (
                    state.view.framed_rect,
                    state.view.framed_whole_tree,
                )
        saved = state.tree_views.get(tree_ptr)
        if saved is None:
            # No saved framing — frame the whole tree for the new tree.
            from ..geo.framing import _compute_frame_all_rect

            area_ptr = None
            try:
                area_ptr = bpy.context.area.as_pointer()
            except (AttributeError, ReferenceError):
                pass
            saved_rect = _compute_frame_all_rect(space, region, area_ptr)
            whole_tree = True
        else:
            saved_rect, whole_tree = saved
        if saved_rect is not None:
            state.view.framed_rect = saved_rect
        # A restored frame keeps the framing it was authored with, whole-tree or
        # not, so it re-fits against this tree the same way it did before.
        state.view.framed_whole_tree = whole_tree
        state.view.framed_key = None
        state.last_tree_ptr = tree_ptr
        if shared.tree_data is None:
            # Nothing compiled for this tree yet, so the panel has no content to
            # draw until the compile lands. Compile on the next event-loop
            # iteration instead of waiting out the debounce delay, which would
            # leave the panel blank for that whole window before the map pops in.
            state.request_immediate_compile()

    # Re-fit the framed world rect when the content rect changed (type-list
    # extent, panel size, or placement): both type-list modes then show the
    # same area of the tree, scaled to fit the available space.
    _refit_framed_view(state)

    _clamp_pan_to_viewport(space, region, state, visible)

    # Refresh tree data through one settle scheduler. Position-only changes
    # (node drags) are deferred so bounds, nodes, and wires update together;
    # anything else debounces a full compile. While a node gesture runs the
    # timer holds and polls instead of firing, so no compile lands mid-drag.
    old_fingerprint = shared.fingerprint
    delay = settings.debounce_delay
    if interaction_active:
        # Hold the refresh for the whole gesture. The poll re-reads the tree
        # once the modal ends, so the drag never pays for a compile.
        if shared.pending_timer is None:
            _schedule_settle(
                shared,
                _make_settle_flush(
                    shared,
                    node_tree,
                    colors,
                    settings,
                    master_alpha,
                    ui_scale,
                    include_selection,
                    include_labels,
                    include_color,
                ),
                delay,
            )
            shared.pending_fingerprint = current_fingerprint
            shared.pending_immediate = False
        shared.force_immediate = False
    elif old_fingerprint != current_fingerprint:
        if _is_move_only_diff(old_fingerprint, current_fingerprint):
            # Freeze everything until settle: defer node position patches
            # and the wire unfreeze to the debounced settle flush so that
            # auto-bounds, nodes, and wires all update together instead of
            # staggering (bounds -> nodes -> wires) during a drag.
            shared.pending_settle_flush = True
        # An expanding type list needs compiled type stats to measure its
        # target width; list click actions also request an immediate compile
        # so the visual feedback is not delayed by the debounce interval.
        want_immediate = (state.list.anim_active and state.list.anim_target < 0) or shared.force_immediate
        # Always keep a settle timer armed: it flushes frozen wire/marker
        # batches (forced via pending_settle_flush) or runs the pending full
        # compile. Re-arm (push back) only when the fingerprint changed again
        # since arming; identical-fingerprint redraw streams (list animation,
        # hover) must leave the live timer alone so the settle event cannot be
        # starved by continuous redraws.
        now = time.perf_counter()
        rearm = shared.pending_timer is None
        if not rearm:
            if shared.pending_fingerprint != current_fingerprint and now < shared.pending_timer_deadline:
                rearm = True
            elif want_immediate and not shared.pending_immediate:
                # A deferred timer cannot serve an immediate request; re-arm
                # so the compile fires on the next event loop iteration.
                rearm = True
        if rearm:
            _schedule_settle(
                shared,
                _make_settle_flush(
                    shared,
                    node_tree,
                    colors,
                    settings,
                    master_alpha,
                    ui_scale,
                    include_selection,
                    include_labels,
                    include_color,
                ),
                delay,
                want_immediate,
            )
            shared.pending_immediate = want_immediate
            shared.pending_fingerprint = current_fingerprint
            shared.force_immediate = False

    # Build screen-space batches (cached; applies current zoom/pan via matrix)
    # When a structural preference changed, _batches_dirty forces a batch
    # rebuild using the existing tree_data (which still reflects the old
    # settings). The debounce timer will recompile tree_data on the next
    # event-loop iteration, producing a second rebuild with fresh data.
    if state.cache._batches_dirty:
        state.cache._batches_dirty = False
        shared.position_version += 1
    map_anchor_x, map_anchor_y, scale, tree_center_x, tree_center_y = _get_minimap_transform(
        state, space, region, visible
    )
    state.view.map_scale = scale
    highlight_border = (
        _alpha_mul(colors["node_active"], 0.4 * master_alpha)
        if (state.list.hovered_type_label or state.interaction.hovered_node_id)
        else None
    )
    wire_curvature = _get_wire_curvature(settings)
    wire_thickness = settings.wire_thickness
    _ensure_minimap_batches(
        state,
        map_x,
        map_y,
        map_w,
        map_h,
        map_anchor_x,
        map_anchor_y,
        scale,
        tree_center_x,
        tree_center_y,
        ui_scale,
        master_alpha,
        colors["node_backdrop"],
        colors["frame_node"],
        show_borders,
        bool(settings.show_type_list),
        wire_curvature,
        wire_thickness,
        node_outline=colors["node_outline"],
        show_zone_fills=bool(settings.show_zone_fills),
        search_exact_match=settings.search_exact_match,
        search_case_sensitive=settings.search_case_sensitive,
        search_labels_only=settings.search_labels_only,
    )

    try:
        original_blend = gpu.state.blend_get()
    except Exception:
        original_blend = None
    gpu.state.blend_set("ALPHA")

    # Base MVP for the frame's chrome. The top-level matrix is invariant
    # across these draws (every push restores), so thread it down instead
    # of recomposing it per rect.
    base_mvp = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
    panel_roundness = colors["panel_roundness"] * ui_scale

    # Panel Shadow
    _draw_rounded_rect_border(
        map_x - 1,
        map_y - 1,
        map_w + 2,
        map_h + 2,
        panel_roundness,
        _alpha_mul(CHROME_SHADOW_COLOR, master_alpha),
        0.5 * ui_scale,
        mvp=base_mvp,
    )

    # The node content rect drives the backdrop, the chrome cut-out, the content
    # outline, and the scissor below, so resolve it once per frame.
    content_rect = _clamped_map_content_rect(state, map_x, map_y, map_w, map_h)

    _draw_minimap_background(content_rect, colors, master_alpha, panel_roundness, settings, mvp=base_mvp)

    # Clip to the node content area only: everything the minimap draws as
    # content lives inside it, and the surrounding chrome zones keep the panel
    # background instead.
    inner_x, inner_y, inner_w, inner_h = content_rect
    scissor_state = _setup_scissor(inner_x, inner_y, inner_w, inner_h)
    scissor_was_active = scissor_state[0]

    if visible:
        view_x = round(map_anchor_x + (visible[0] - tree_center_x) * scale)
        view_y = round(map_anchor_y + (visible[1] - tree_center_y) * scale)
        view_w = round(max((visible[2] - visible[0]) * scale, 1.0))
        view_h = round(max((visible[3] - visible[1]) * scale, 1.0))
        tint_color = _alpha_mul(colors["active_view_color"], 0.075 * master_alpha)
        _draw_filled_rounded_rect(
            view_x, view_y, view_w, view_h, colors["node_roundness"] * ui_scale, tint_color, mvp=base_mvp
        )

    content_draw.draw_content_batches(
        state,
        settings,
        scale,
        tree_center_x,
        tree_center_y,
        map_anchor_x,
        map_anchor_y,
        master_alpha,
        wire_curvature,
        ui_scale,
        highlight_border,
    )

    _draw_viewport_overlay(
        settings,
        space,
        region,
        map_x,
        map_y,
        map_w,
        map_h,
        map_anchor_x,
        map_anchor_y,
        scale,
        tree_center_x,
        tree_center_y,
        colors,
        master_alpha,
        panel_roundness,
        ui_scale,
        scissor_was_active,
        state,
        visible=visible,
        mvp=base_mvp,
    )

    _draw_marquee(
        state,
        map_x,
        map_y,
        map_w,
        map_h,
        panel_roundness,
        colors,
        master_alpha,
        ui_scale,
        mvp=base_mvp,
    )

    # The scissor clips node content to the content area. Everything after it is
    # panel-fixed chrome and UI laid out inside the panel, so it paints
    # unclipped: the chrome fill reaches the panel edge instead of stopping one
    # pixel short of it.
    _teardown_scissor(scissor_state)

    # Cover any nodes that strayed under the list, search header, or buttons
    # while keeping the framed node area clear.
    _draw_chrome_background(
        content_rect, map_x, map_y, map_w, map_h, colors, master_alpha, panel_roundness, mvp=base_mvp
    )
    _draw_content_outline(
        content_rect,
        colors,
        master_alpha,
        ui_scale,
        panel_roundness,
        _map_content_has_focus(state),
        mvp=base_mvp,
    )

    button_ids = [] if state.buttons.auto_hidden else _visible_button_ids(settings)
    button_layout = _layout_buttons(state, button_ids, map_x, map_y, map_w, map_h, padding, ui_scale, settings)
    state.buttons.rects.clear()
    state.buttons.rects.update(button_layout.rects)
    button_theme = _resolve_button_theme(colors, master_alpha, ui_scale)
    _paint_buttons(button_layout, button_theme, state, settings, ui_scale, master_alpha, mvp=base_mvp)

    # Rebuild the type-list cache before the count text reads the match count
    # it publishes, so a filter toggle updates the corner text in this frame
    # instead of the next one.
    _ensure_type_list_cache(state, settings, colors, master_alpha, ui_scale)
    _draw_node_count(
        settings,
        node_count,
        selected_count,
        state.list.matched_count,
        map_x,
        map_y,
        map_w,
        colors,
        master_alpha,
        ui_scale,
    )

    # The bars stay up while the move-grip drags the panel: hiding them blinked
    # the chrome out mid-drag and dropped the grab targets for no reason.
    _draw_minimap_scrollbars(
        state,
        map_x,
        map_y,
        map_w,
        map_h,
        padding,
        map_anchor_x,
        map_anchor_y,
        scale,
        tree_center_x,
        tree_center_y,
        # Margin-expanded bounds (same rect the frame operators use) so
        # the thumb limits leave breathing room at the content border
        # instead of parking the nodes on it.
        state.view.tree_bounds,
        colors,
        ui_scale,
        master_alpha,
        content_rect=_get_map_content_rect(state),
        mvp=base_mvp,
    )

    try:
        gpu.state.blend_set(original_blend if original_blend else "NONE")
    except Exception:
        gpu.state.blend_set("NONE")

    # Interactive node-type list zone (drawn unclipped, on top of map content)
    try:
        gpu.state.blend_set("ALPHA")
        _draw_type_list(
            settings, state, map_x, map_y, map_w, map_h, padding, colors, master_alpha, ui_scale, mvp=base_mvp
        )

        dragging = (
            state.view.moving
            or state.interaction.pressed
            or state.interaction.resize_active is not None
            or state.list.dragging_width is not None
            or state.list.scrollbar.dragging
        )
        hovered_minimap = state.interaction.hovered_minimap or dragging
        _draw_moving_border(
            map_x,
            map_y,
            map_w,
            map_h,
            panel_roundness,
            colors,
            master_alpha,
            ui_scale,
            state.view.moving,
            state.view.snapped,
            hovered_minimap,
            settings.current_position,
            mvp=base_mvp,
        )
        _draw_resize_handles(
            map_x, map_y, map_w, map_h, colors, master_alpha, ui_scale, panel_roundness, state, mvp=base_mvp
        )
        if state.buttons.pressed_button_id == "DRAG":
            # The moving overlay above smothers the grip's pressed fill, so
            # repaint the grip last to keep it visible while dragging, whether
            # it sits in the row or reuses the list-zone toolbar slot.
            if "DRAG" in button_layout.rects:
                _paint_buttons(
                    button_layout,
                    button_theme,
                    state,
                    settings,
                    ui_scale,
                    master_alpha,
                    mvp=base_mvp,
                    only_id="DRAG",
                )
            elif "DRAG" in state.buttons.rects:
                _paint_button_only(
                    "DRAG",
                    state.buttons.rects["DRAG"],
                    button_theme,
                    state,
                    settings,
                    ui_scale,
                    master_alpha,
                    mvp=base_mvp,
                )

    finally:
        try:
            gpu.state.blend_set(original_blend if original_blend else "NONE")
        except Exception:
            gpu.state.blend_set("NONE")
