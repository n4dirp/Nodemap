"""Provide viewport and node-tree framing logic for the minimap."""

import bpy

from ..core.constants import CONTENT_PADDING, EDITOR_FIT_MARGIN, MAX_FRAME_ZOOM, VIEW_INDICATOR_INSET_PX
from ..core.helpers import (
    _expand_bounds_margin,
    _get_node_dims,
    _get_node_tree_bounds,
    _get_ui_scale,
)
from ..core.state import _state
from .transforms import (
    _follow_view_enabled,
    _get_map_content_rect,
    _get_visible_rect,
    _mark_view_authored,
    _set_framed_rect,
    _world_rect_at_zoom,
)


def _compute_frame_all_rect(
    space: bpy.types.SpaceNodeEditor | None = None,
    region: bpy.types.Region | None = None,
    area_ptr: int | None = None,
) -> tuple[float, float, float, float] | None:
    """Return the tree-space rect that frames the entire node tree.

    Also updates ``minimap_state.view.tree_bounds``. When ``use_follow_view``
    is enabled the editor viewport is included in the rect, so clamping cannot
    clip nodes afterward.
    """
    minimap_state = _state(area_ptr)
    if space is None:
        space = bpy.context.space_data
    if region is None:
        region = bpy.context.region
    if not space or not region:
        return None
    node_tree = space.edit_tree
    if not node_tree:
        return None

    bounds = minimap_state.view.raw_tree_bounds
    if bounds is None:
        bounds = _get_node_tree_bounds(node_tree.nodes)

    # Use the content rect height (not the full panel height) for the margin
    # computation, so the horizontal expansion matches the actual drawable area.
    # The button inset reserves space at the top, making the content rect shorter
    # than the panel; using map_h overestimates inner_h and under-scales the margin.
    _left, _bottom, _content_w, content_h = _get_map_content_rect(minimap_state)
    padding = minimap_state.view.inner_padding
    bounds = _expand_bounds_margin(
        bounds, _get_ui_scale(), content_h + 2 * padding, padding
    )
    minimap_state.view.tree_bounds = bounds

    if not _follow_view_enabled():
        return bounds

    visible = _get_visible_rect(space, region)
    if not visible:
        return bounds
    return (
        min(bounds[0], visible[0]),
        min(bounds[1], visible[1]),
        max(bounds[2], visible[2]),
        max(bounds[3], visible[3]),
    )


def frame_all(
    space: bpy.types.SpaceNodeEditor | None = None,
    region: bpy.types.Region | None = None,
    area_ptr: int | None = None,
) -> None:
    """Adjust minimap zoom/pan to frame the entire node tree."""
    target = _compute_frame_all_rect(space, region, area_ptr)
    if target is None:
        return
    minimap_state = _state(area_ptr)
    _set_framed_rect(minimap_state, target, whole_tree=True)
    _mark_view_authored(minimap_state)
    # Force a batch rebuild on the next draw: the one-shot zoom/pan change must
    # re-bake nodes/text at the new scale immediately, not wait for a settle
    # window that may never flush (operators stop after a single redraw).
    minimap_state.cache._batches_dirty = True
    _redraw()


def _frame_to_bounds(
    target_bounds: tuple[float, float, float, float],
    area_ptr: int | None = None,
    inset_px: float = VIEW_INDICATOR_INSET_PX,
) -> None:
    """Adjust minimap zoom/pan to frame the given bounds in tree coordinates.

    *inset_px* keeps the framed bounds that many pixels inside the content
    outline.
    """
    minimap_state = _state(area_ptr)
    _set_framed_rect(minimap_state, target_bounds, inset_px)
    _mark_view_authored(minimap_state)
    # Force a batch rebuild on the next draw (see frame_all).
    minimap_state.cache._batches_dirty = True
    _redraw()


def _get_selected_bounds(nodes) -> tuple[float, float, float, float] | None:
    """Return the ``(min_x, min_y, max_x, max_y)`` bounds of the selected nodes, or None."""
    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")
    for node in nodes:
        if not node.select:
            continue
        node_w, node_h = _get_node_dims(node)
        node_x, node_y = node.location_absolute.x, node.location_absolute.y
        min_x = min(min_x, node_x)
        max_x = max(max_x, node_x + node_w)
        min_y = min(min_y, node_y - node_h)
        max_y = max(max_y, node_y)
    if min_x == float("inf"):
        return None
    return min_x, min_y, max_x, max_y


def _compute_frame_selected_targets(
    space: bpy.types.SpaceNodeEditor | None = None,
    region: bpy.types.Region | None = None,
    area_ptr: int | None = None,
) -> tuple[float, float, float, float] | None:
    """Return the tree-space rect that frames the selected nodes.

    A single regular node yields a rect centered on it at the current zoom,
    which keeps the zoom. Return ``None`` when nothing is selected or data is
    unavailable.
    """
    minimap_state = _state(area_ptr)
    if space is None:
        space = bpy.context.space_data
    if not space or space.type != "NODE_EDITOR":
        return None
    node_tree = space.edit_tree
    if not node_tree:
        return None

    selected = [n for n in node_tree.nodes if n.select]
    if not selected:
        return None

    # Use cached bounds from the snapshot when available, otherwise compute.
    bounds = minimap_state.view.snapshot_selected_bounds
    if bounds is None:
        bounds = _get_selected_bounds(selected)
    if bounds is None:
        return None
    min_x, min_y, max_x, max_y = bounds

    raw_bounds = minimap_state.view.raw_tree_bounds
    if raw_bounds is None:
        raw_bounds = _get_node_tree_bounds(node_tree.nodes)
    # Use the content rect height for the margin computation (see _compute_frame_all_rect).
    _left, _bottom, _content_w, content_h = _get_map_content_rect(minimap_state)
    padding = minimap_state.view.inner_padding
    minimap_state.view.tree_bounds = _expand_bounds_margin(
        raw_bounds, _get_ui_scale(), content_h + 2 * padding, padding
    )

    rect = minimap_state.view.rect
    _, _, map_w, map_h = rect

    if len(selected) > 1 or selected[0].type == "FRAME":
        margin_px = (CONTENT_PADDING * 2) * _get_ui_scale()
        bounds_h = max(max_y - min_y, 1.0)
        inner_h = max(rect[3] - 2 * minimap_state.view.inner_padding, 1.0)
        margin = margin_px * bounds_h / inner_h
        return (min_x - margin, min_y - margin, max_x + margin, max_y + margin)

    # Keep the zoom by building the target as the inverse of the inset fit the
    # caller applies: deriving it from the visible rect instead would shave the
    # inset off the zoom on every call and creep out on repeated framing.
    return _world_rect_at_zoom(
        minimap_state,
        minimap_state.view.user_zoom,
        (min_x + max_x) / 2,
        (min_y + max_y) / 2,
        VIEW_INDICATOR_INSET_PX,
    )


def _compute_editor_frame_selected_targets(
    space: bpy.types.SpaceNodeEditor | None = None,
    region: bpy.types.Region | None = None,
) -> tuple[float, float, float, float] | None:
    """Compute the editor viewport rect that frames the selected nodes.

    A single regular node is centered while the viewport size is kept.
    Return tree-space ``(left, bottom, right, top)`` or ``None`` when
    unavailable.
    """
    if space is None:
        space = bpy.context.space_data
    if region is None:
        region = bpy.context.region
    if not space or space.type != "NODE_EDITOR" or not region:
        return None
    node_tree = space.edit_tree
    if not node_tree:
        return None

    visible = _get_visible_rect(space, region)
    if not visible:
        return None

    selected = [n for n in node_tree.nodes if n.select]
    if not selected:
        return None
    bounds = _get_selected_bounds(selected)
    if bounds is None:
        return None
    min_x, min_y, max_x, max_y = bounds
    sel_cx = (min_x + max_x) / 2
    sel_cy = (min_y + max_y) / 2
    viewport_w = visible[2] - visible[0]
    viewport_h = visible[3] - visible[1]

    if len(selected) > 1 or selected[0].type == "FRAME":
        bounds_w = max(max_x - min_x, 1.0)
        bounds_h = max(max_y - min_y, 1.0)
        margin_x = bounds_w * EDITOR_FIT_MARGIN
        margin_y = bounds_h * EDITOR_FIT_MARGIN
        left, bottom, right, top = min_x - margin_x, min_y - margin_y, max_x + margin_x, max_y + margin_y

        # Limit zoom-in so tiny selections do not magnify excessively.
        half_w = max((right - left) / 2, viewport_w / MAX_FRAME_ZOOM / 2)
        half_h = max((top - bottom) / 2, viewport_h / MAX_FRAME_ZOOM / 2)
        cx = (left + right) / 2
        cy = (bottom + top) / 2
        return cx - half_w, cy - half_h, cx + half_w, cy + half_h

    return sel_cx - viewport_w / 2, sel_cy - viewport_h / 2, sel_cx + viewport_w / 2, sel_cy + viewport_h / 2


def frame_selected(
    space: bpy.types.SpaceNodeEditor | None = None,
    region: bpy.types.Region | None = None,
    area_ptr: int | None = None,
) -> None:
    """Adjust minimap zoom and pan to frame the selected nodes.

    A single regular node is centered without changing the zoom level.
    """
    targets = _compute_frame_selected_targets(space, region, area_ptr)
    if targets is None:
        return
    minimap_state = _state(area_ptr)
    _set_framed_rect(minimap_state, targets)
    _mark_view_authored(minimap_state)
    # Force a batch rebuild on the next draw (see frame_all).
    minimap_state.cache._batches_dirty = True
    _redraw()


def frame_view(
    space: bpy.types.SpaceNodeEditor | None = None,
    region: bpy.types.Region | None = None,
    area_ptr: int | None = None,
) -> None:
    """Adjust minimap zoom/pan to frame the current editor viewport."""
    minimap_state = _state(area_ptr)
    if space is None:
        space = bpy.context.space_data
    if region is None:
        region = bpy.context.region
    if not space or not region:
        return
    node_tree = space.edit_tree
    if not node_tree:
        return

    visible = _get_visible_rect(space, region)
    if not visible:
        return

    raw_bounds = minimap_state.view.raw_tree_bounds
    if raw_bounds is None:
        raw_bounds = _get_node_tree_bounds(node_tree.nodes)
    # Use the content rect height for the margin computation (see _compute_frame_all_rect).
    _left, _bottom, _content_w, content_h = _get_map_content_rect(minimap_state)
    padding = minimap_state.view.inner_padding
    minimap_state.view.tree_bounds = _expand_bounds_margin(
        raw_bounds, _get_ui_scale(), content_h + 2 * padding, padding
    )
    # The inset fit keeps the editor viewport rect inside the content outline
    # instead of on its border.
    _frame_to_bounds(visible, area_ptr)


def _redraw() -> None:
    """Redraw all NODE_EDITOR areas."""
    from ..core.helpers import redraw_ui

    redraw_ui("NODE_EDITOR")
