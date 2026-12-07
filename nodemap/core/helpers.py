"""Provide shared helper utilities for the node minimap."""

from __future__ import annotations

import logging
import time

import blf
import bpy

from .. import __package__ as base_package
from .buttons import _visible_button_ids
from .constants import (
    ASSET_SHELF_HEIGHT,
    BUTTON_SIZE,
    CONTEXT_PATH_HEIGHT,
    ELEMENT_GAP,
    EMPTY_FINGERPRINT,
    LABEL_MARGIN_PX,
    MINIMAP_MARGIN,
    PAN_ANIM_INTERVAL,
    TYPE_LIST_ANIM_DURATION,
    TYPE_LIST_FONT_SIZE,
    TYPE_LIST_MIN_WIDTH,
    TYPE_LIST_RESERVE_LEFT,
    TYPE_LIST_RESERVE_TOP,
)
from .node_label import _label_fingerprint_parts

logger = logging.getLogger(base_package)


def get_addon_preferences(context=None):
    """Get addon preferences from Blender context."""
    try:
        ctx = context or bpy.context
        if not ctx or not getattr(ctx, "preferences", None):
            return None
        addon = ctx.preferences.addons.get(base_package)
        if addon is None:
            return None
        return addon.preferences
    except (AttributeError, ReferenceError):
        return None


def redraw_ui(mode: str = "VIEW_3D", area_pointer: int | None = None, log: bool = True) -> None:
    """Redraw all areas matching the given mode, or a specific area by pointer.

    Pass *log=False* for a repeating background refresh, which would otherwise
    flood the console at the tick rate.
    """
    ctx = bpy.context
    if not ctx or not ctx.window_manager:
        return
    for window in ctx.window_manager.windows:
        screen = window.screen
        for area in screen.areas:
            if area_pointer is not None:
                try:
                    if area.as_pointer() != area_pointer:
                        continue
                except ReferenceError:
                    continue
            if mode == "ALL" or area.type == mode:
                area.tag_redraw()
                if log:
                    logger.debug("redraw_ui: %s area=%d", area.type if mode == "ALL" else mode, area.as_pointer())


def _get_ui_scale() -> float:
    """Return the Blender UI scale factor, defaulting to 1.0 when unavailable.

    The preference reports 0 in background/headless contexts, where there is no
    window to supply a real scale.
    """
    return float(bpy.context.preferences.system.ui_scale) or 1.0


def _button_row_inset(
    settings, ui_scale: float, auto_hidden: bool = False, list_placement: str = "LEFT", list_width: float = 0.0
) -> float:
    """Return the top content inset reserved for the minimap button row."""
    if settings is None or not getattr(settings, "reserve_button_space", True):
        return 0.0
    if auto_hidden:
        return 0.0
    row_ids = _visible_button_ids(settings)
    if bool(getattr(settings, "show_type_list", False)):
        row_ids = [button_id for button_id in row_ids if button_id not in ("LIST", "LIST_MENU")]
    if list_placement == "TOP" and list_width > 0:
        row_ids = [button_id for button_id in row_ids if button_id != "DRAG"]
    if not row_ids:
        return 0.0
    return round(BUTTON_SIZE * ui_scale) + ELEMENT_GAP * ui_scale


def _reduce_motion_enabled() -> bool:
    """Return True when the Reduce Motion accessibility option is on (Blender 5.0+)."""
    view = getattr(bpy.context.preferences, "view", None)
    return bool(getattr(view, "use_reduce_motion", False))


def _get_node_dims(node: bpy.types.Node, ui_scale: float | None = None) -> tuple[float, float]:
    """Return width and height ensuring positive float values."""
    if ui_scale is None:
        ui_scale = _get_ui_scale()
    if node.hide:
        return 100.0, 30.0
    dims = node.dimensions
    if len(dims) >= 2:
        try:
            node_w = abs(float(dims[0]))
            if node_w == 0:
                node_w = abs(float(node.width))
        except (TypeError, ValueError, IndexError):
            node_w = abs(float(node.width))
        try:
            node_h = abs(float(dims[1]))
            if node_h == 0:
                node_h = abs(float(node.height))
        except (TypeError, ValueError, IndexError):
            node_h = abs(float(node.height))
    else:
        node_w = abs(float(node.width))
        node_h = abs(float(node.height))

    return max(node_w / ui_scale, 5.0), max(node_h / ui_scale, 5.0)


def _get_node_tree_bounds(nodes: bpy.types.Nodes) -> tuple[float, float, float, float]:
    """Compute the bounding box of all nodes in a node tree as (min_x, min_y, max_x, max_y)."""
    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")
    ui_scale = _get_ui_scale()
    for node in nodes:
        node_w, node_h = _get_node_dims(node, ui_scale)
        node_x, node_y = node.location_absolute.x, node.location_absolute.y
        min_x = min(min_x, node_x)
        max_x = max(max_x, node_x + node_w)
        min_y = min(min_y, node_y - node_h)
        max_y = max(max_y, node_y)

    if min_x == float("inf"):
        return 0.0, 0.0, 200.0, 200.0
    return min_x, min_y, max_x, max_y


def _expand_bounds_margin(
    bounds: tuple[float, float, float, float], ui_scale: float, map_h: float, padding: float
) -> tuple[float, float, float, float]:
    """Expand tree bounds by a small margin so frame labels stay inside the minimap.

    The horizontal expansion is symmetric so the expanded bounds stay centered
    on the raw bounds center. An asymmetric expansion would shift the center and
    produce uneven padding when the view fits the expanded bounds.
    """
    bbox_h = max(bounds[3] - bounds[1], 1.0)
    inner_h = max(map_h - 2 * padding, 1.0)
    margin = LABEL_MARGIN_PX * ui_scale * bbox_h / inner_h
    # Keep the total horizontal headroom (label space) but split it evenly so
    # the expanded bounds center matches the raw bounds center.
    half_expand = margin + 75.0
    return (bounds[0] - half_expand, bounds[1] - margin, bounds[2] + half_expand, bounds[3] + margin)


def _find_node_at(nodes: bpy.types.Nodes, tree_x: float, tree_y: float) -> bpy.types.Node | None:
    """Find the hovered node via true box intersection, favoring top-level over frames."""
    best_node = None
    for node in nodes:
        node_w, node_h = _get_node_dims(node)
        node_x, node_y = node.location_absolute.x, node.location_absolute.y

        # Checking exact bounds since layout is strictly Y-down
        if node_x <= tree_x <= node_x + node_w and (node_y - node_h) <= tree_y <= node_y:
            if node.type != "FRAME":
                return node
            else:
                best_node = node
    return best_node


def _get_area_and_region_under_mouse(context, event) -> tuple:
    """Return the area and WINDOW region under the mouse cursor."""
    window = getattr(context, "window", None)
    if not window:
        return None, None
    mouse_x, mouse_y = event.mouse_x, event.mouse_y
    for area in window.screen.areas:
        if area.x <= mouse_x <= area.x + area.width and area.y <= mouse_y <= area.y + area.height:
            for region in area.regions:
                if (
                    region.type == "WINDOW"
                    and region.x <= mouse_x <= region.x + region.width
                    and region.y <= mouse_y <= region.y + region.height
                ):
                    return area, region
    return None, None


def _get_safe_bounds(
    area: bpy.types.Area,
    region: bpy.types.Region,
) -> tuple[int, int, int, int]:
    """Compute drawable region bounds excluding toolbars, shelves, headers, and UI panels."""
    left = 0
    bottom = 0
    right = region.width
    top = region.height

    for sub_region in area.regions:
        if sub_region.type == "TOOLS":
            left = max(left, sub_region.width)
        elif "ASSET_SHELF" in sub_region.type:
            bottom = max(bottom, sub_region.height)
        elif sub_region.type == "UI":
            right = min(right, region.width - sub_region.width)

    return int(left), int(bottom), int(right), int(top)


def clamp_free_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    safe: tuple[float, float, float, float],
    x_margin: float,
    y_margin: float,
    margin: float,
) -> tuple[float, float]:
    """Return a ``(x, y)`` origin clamped so the ``(w, h)`` rect stays fully inside safe bounds.

    Only the origin moves; the rect is never shrunk, so free dragging stops at
    the borders instead of squeezing the map away. ``y_margin`` guards the top
    edge (context path) and ``margin`` the bottom edge (asset shelf), matching
    the insets the docked positions use.
    """
    sx, sy, ex, ey = safe
    min_x = sx + x_margin
    max_x = ex - x_margin - w
    min_y = sy + margin
    max_y = ey - y_margin - h
    return min(max(x, min_x), max_x), min(max(y, min_y), max_y)


def _get_minimap_margins(space, corner: str, ui_scale: float) -> tuple[float, float, float]:
    """Return ``(x_margin, y_margin, margin_bottom)`` based on corner and visible UI elements.

    Adjust margins when the breadcrumb context path or compositing asset shelf
    occupies space near the minimap corner. ``margin_bottom`` is the
    additional margin on the edge opposite the header.
    """
    is_compositor = space.node_tree is not None and space.node_tree.type == "COMPOSITING"
    show_asset_shelf = getattr(space, "show_region_asset_shelf", False)
    show_context_path = getattr(space.overlay, "show_context_path", False)

    x_margin = MINIMAP_MARGIN * ui_scale
    y_margin = x_margin
    margin_bottom = x_margin

    context_margin = (MINIMAP_MARGIN + CONTEXT_PATH_HEIGHT) * ui_scale
    shelf_margin = (MINIMAP_MARGIN + ASSET_SHELF_HEIGHT) * ui_scale

    # Classify the dock by which vertical edge it sits near: top corners and
    # the top border treat the context path above and the asset shelf below;
    # bottom docks mirror that.
    docks_bottom = corner in ("BOTTOM_RIGHT", "BOTTOM_LEFT", "BOTTOM_BORDER")
    if docks_bottom:
        if is_compositor and show_asset_shelf:
            y_margin = shelf_margin
        if show_context_path:
            margin_bottom = context_margin
    else:
        if show_context_path:
            y_margin = context_margin
        if is_compositor and show_asset_shelf:
            margin_bottom = shelf_margin

    return x_margin, y_margin, margin_bottom


def _compact_node_label(label: str) -> str:
    """Return the compact form of a node label, mirroring Blender's compact sidebar tabs.

    A multi-word label keeps the first character of its first two words, and a
    single-word label keeps its first two characters, so ``Mix Shader`` becomes
    ``MS`` and ``Name`` becomes ``Na``. A leading symbol or emoji is kept on its
    own, and the original casing is preserved. A label with no visible text, such
    as a whitespace-only custom label, returns an empty string.
    """
    label = label.strip()
    if not label:
        return ""
    # An emoji or symbol can span several bytes; Blender only treats it as its own
    # title when the first character takes more than two bytes of UTF-8.
    if len(label[0].encode("utf-8")) > 2:
        return label[0]
    if len(label) > 1 and len(label[1].encode("utf-8")) == 1 and label[1].isupper():
        return label[:2]
    words = label.split()
    if len(words) > 1:
        return words[0][0] + words[1][0]
    return label[:2]


def _text_cap_height(font_id: int, font_size: int) -> float:
    """Return the cap height of a font at a size, for baseline-anchored centering.

    ``blf.dimensions`` measures the glyph box from the baseline, so a probe with a
    descender reports cap height plus that descender and centers one descender too
    low — an error that grows with the font size. A caps-only probe keeps the box
    entirely above the baseline, so ``(box_height - cap_height) / 2`` centers the
    glyph mass the way Blender's own icon labels do.
    """
    blf.size(font_id, font_size)
    return blf.dimensions(font_id, "A")[1]


def _get_node_label_lines(label: str, font_id: int, font_size: int, max_width: float, max_lines: int = 3) -> list[str]:
    """Wrap a label into up to max_lines, each fitting within max_width pixels."""
    blf.size(font_id, font_size)
    words = label.split()
    if not words:
        return []
    if blf.dimensions(font_id, label)[0] <= max_width:
        return [label]
    lines = []
    word_index = 0
    while word_index < len(words) and len(lines) < max_lines:
        line_words = [words[word_index]]
        word_index += 1
        while word_index < len(words):
            candidate = " ".join(line_words + [words[word_index]])
            candidate_width, _ = blf.dimensions(font_id, candidate)
            if candidate_width > max_width:
                break
            line_words.append(words[word_index])
            word_index += 1
        lines.append(" ".join(line_words))
    return lines


def _type_list_size(settings, placement: str) -> int:
    """Return the type-list extent preference in pixels for a placement."""
    return settings.type_list_height if placement == "TOP" else settings.type_list_width


def _get_type_list_width(
    settings,
    minimap_state,
    panel_w: float,
    ui_scale: float,
    font_size: int = TYPE_LIST_FONT_SIZE,
    panel_h: float = 0.0,
) -> float:
    """Return the type-list zone extent in pixels (0 when disabled).

    Clamped to ``TYPE_LIST_MIN_WIDTH`` and to the panel's reference axis minus
    the placement reserve. The extent never depends on measured content, so
    content clips or shows extra padding instead. *panel_w*/*panel_h* is the
    panel size the list mode is heading to, already clamped to the editor area.
    """
    if not settings or not settings.show_type_list or not settings.use_interactive:
        return 0.0
    tree_data = minimap_state.tree_data()
    type_stats = tree_data.get("type_stats") if tree_data else None
    if not type_stats:
        return 0.0

    is_top = minimap_state.list.list_placement == "TOP" and panel_h > 0
    raw_width = _type_list_size(settings, "TOP" if is_top else "LEFT") * ui_scale
    reference_w = panel_h if is_top else panel_w
    reserve = TYPE_LIST_RESERVE_TOP if is_top else TYPE_LIST_RESERVE_LEFT
    max_w = max(0.0, reference_w - reserve * ui_scale)
    return min(max(raw_width, TYPE_LIST_MIN_WIDTH * ui_scale), max_w)


def start_list_width_animation(minimap_state, settings) -> None:
    """Begin animating the type-list zone width after a toggle-button click.

    An expansion defers the target measurement to the draw step, because
    measurable type stats only exist once the pending tree compile lands.
    """
    if _reduce_motion_enabled():
        return
    if not settings or not settings.use_animations:
        return
    minimap_state.list.anim_active = True
    minimap_state.list.anim_from = minimap_state.list.list_width
    minimap_state.list.anim_target = 0.0 if not settings.show_type_list else -1.0
    minimap_state.list.anim_duration = TYPE_LIST_ANIM_DURATION
    minimap_state.list.anim_start = time.perf_counter()


def _schedule_list_anim_redraw(minimap_state) -> None:
    """Schedule a one-shot timer tick that forces a redraw while the list animates."""
    if minimap_state.list.anim_timer is not None:
        return

    def _tick() -> None:
        minimap_state.list.anim_timer = None
        if minimap_state.list.anim_active:
            redraw_ui("NODE_EDITOR")

    try:
        bpy.app.timers.register(_tick, first_interval=PAN_ANIM_INTERVAL)
        minimap_state.list.anim_timer = _tick
    except (RuntimeError, ValueError):
        pass


def _get_tree_snapshot(
    node_tree,
    include_selection: bool = True,
    include_labels: bool = True,
    include_color: bool = True,
) -> tuple[
    tuple,
    tuple[float, float, float, float],
    int,
    tuple[float, float, float, float] | None,
    int,
]:
    """Return ``(fingerprint, raw bounds, node count, selected_bounds, selected count)``.

    The fingerprint includes an order-independent link endpoint signature, so
    rewires that keep the link count stable still invalidate the compile. The
    counts cover every node in the tree, including frames and reroutes. The
    width and height slots carry the drawn dimensions, so an edit that resizes a
    node body without moving it (a collapsed node panel) recompiles as well.

    *include_labels* and *include_color* gate the label and color slots on the
    display settings that consume them, so hidden labels and colors cost nothing
    per frame. The caller must pass the same flags to the compile step, or the
    fingerprints will differ on every frame.
    """
    if not node_tree or not hasattr(node_tree, "nodes") or len(node_tree.nodes) == 0:
        return EMPTY_FINGERPRINT, (0.0, 0.0, 200.0, 200.0), 0, None, 0
    nodes = node_tree.nodes
    ui_scale = _get_ui_scale()

    loc_sum = 0.0
    width_sum = 0.0
    height_sum = 0.0
    mute_sum = 0
    hide_sum = 0
    select_sum = 0
    label_sum = 0
    color_sum = 0

    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")

    sel_min_x = sel_min_y = float("inf")
    sel_max_x = sel_max_y = float("-inf")

    for node in nodes:
        node_loc_abs = node.location_absolute
        node_x = node_loc_abs.x
        node_y = node_loc_abs.y
        loc_sum += node_x + node_y

        try:
            dims = node.dimensions
            height_raw = abs(dims[1])
            dimensions_width = abs(dims[0])
        except (AttributeError, TypeError, IndexError):
            height_raw = abs(node.height)
            dimensions_width = 0.0
        # A live node reports its width through dimensions; fall back to the
        # stored width when the node has not been laid out yet.
        if dimensions_width > 0:
            width = dimensions_width
        else:
            width = abs(node.width)
        # Reuse the dimensions width instead of paying a second RNA read for
        # the width slot.
        width_sum += width
        # The drawn height sizes the node body, so a height-only edit — a node
        # panel collapsing, a socket row appearing or disappearing — has to land
        # in the fingerprint too, or the compile keeps the stale body rect while
        # the bounds already moved.
        height = height_raw if height_raw > 0 else abs(node.height)
        height_sum += height

        if node.mute:
            mute_sum += 1
        if node.hide:
            hide_sum += 1
            bounds_w, bounds_h = 100.0, 30.0
        else:
            bounds_w = max(width / ui_scale, 5.0)
            bounds_h = max(height / ui_scale, 5.0)

        if include_selection and node.select:
            select_sum += 1
            if node_x < sel_min_x:
                sel_min_x = node_x
            if node_x + bounds_w > sel_max_x:
                sel_max_x = node_x + bounds_w
            if node_y - bounds_h < sel_min_y:
                sel_min_y = node_y - bounds_h
            if node_y > sel_max_y:
                sel_max_y = node_y
        if include_labels:
            label_sum += hash(_label_fingerprint_parts(node))
        if include_color:
            if node.use_custom_color:
                color_sum += hash((True, node.color_tag, *node.color))
            else:
                color_sum += hash((False, node.color_tag))

        right_x = node_x + bounds_w
        bottom_y = node_y - bounds_h
        if node_x < min_x:
            min_x = node_x
        if right_x > max_x:
            max_x = right_x
        if bottom_y < min_y:
            min_y = bottom_y
        if node_y > max_y:
            max_y = node_y

    links_count = 0
    link_sum = 0
    if hasattr(node_tree, "links"):
        links = node_tree.links
        links_count = len(links)
        # An order-independent endpoint signature catches link rewires that
        # keep the link count unchanged. Socket pointers also catch a rewire
        # between two sockets of the same node, which a node-name pair misses.
        for link in links:
            from_socket = link.from_socket
            to_socket = link.to_socket
            if from_socket is not None and to_socket is not None:
                link_sum += from_socket.as_pointer() ^ to_socket.as_pointer()
    active_node_name = ""
    if include_selection:
        active_node = nodes.active
        if active_node:
            active_node_name = active_node.name

    fingerprint = (
        len(nodes),
        loc_sum,
        active_node_name,
        select_sum,
        mute_sum,
        hide_sum,
        width_sum,
        height_sum,
        links_count,
        label_sum,
        color_sum,
        link_sum,
    )
    bounds = (min_x, min_y, max_x, max_y) if min_x != float("inf") else (0.0, 0.0, 200.0, 200.0)
    selected_bounds = (sel_min_x, sel_min_y, sel_max_x, sel_max_y) if sel_min_x != float("inf") else None
    return fingerprint, bounds, len(nodes), selected_bounds, select_sum


def get_tree_fingerprint(
    node_tree,
    include_selection: bool = True,
    include_labels: bool = True,
    include_color: bool = True,
) -> tuple:
    """Return a lightweight fingerprint of the node tree structure, labels, and selection states."""
    return _get_tree_snapshot(node_tree, include_selection, include_labels, include_color)[0]
