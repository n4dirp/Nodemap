"""Provide scrollbar hit-tests and drag appliers for the minimap and type list."""

from ..core.constants import HANDLE_THICKNESS, SCROLLBAR_HIT_PAD, SCROLLBAR_PROXIMITY_RADIUS, SCROLLBAR_PROXIMITY_STEPS
from ..core.helpers import _get_ui_scale
from ..core.state import MinimapState, ScrollbarState
from ..geo.transforms import _clamp_pan_to_viewport, _get_minimap_transform, _minimap_world_rect


def _vertical_scrollbar_hit(
    mouse_x: int, mouse_y: int, bar: ScrollbarState, hit_pad: float, clamp_right: float | None = None
) -> bool:
    """Return True when the cursor is over a vertical scrollbar gutter.

    *clamp_right* caps the right hit pad so it never bleeds into a neighbouring
    hover zone.
    """
    track = bar.track
    if not track:
        return False
    x, y, w, h = track
    right = x + w + hit_pad
    if clamp_right is not None:
        right = min(right, clamp_right)
    return x - hit_pad <= mouse_x <= right and y <= mouse_y <= y + h


def _horizontal_scrollbar_hit(
    mouse_x: int,
    mouse_y: int,
    bar: ScrollbarState,
    hit_pad: float,
    clamp_top: float | None = None,
    clamp_bottom: float | None = None,
) -> bool:
    """Return True when the cursor is over a horizontal scrollbar gutter.

    *clamp_top* and *clamp_bottom* cap the hit pad so it never bleeds into a
    neighbouring hover zone.
    """
    track = bar.track
    if not track:
        return False
    x, y, w, h = track
    top = y - hit_pad
    bottom = y + h + hit_pad
    if clamp_top is not None:
        top = max(top, clamp_top)
    if clamp_bottom is not None:
        bottom = min(bottom, clamp_bottom)
    return x <= mouse_x <= x + w and top <= mouse_y <= bottom


def _list_scrollbar_hit(region_x: int, region_y: int, state: MinimapState) -> bool:
    """Return True when the cursor is over the type-list scrollbar gutter.

    The right hit pad must not bleed into the list/map divider band, where the
    LIST resize handle owns hover.
    """
    if state.list.scroll_max <= 0:
        return False
    hit_pad = SCROLLBAR_HIT_PAD * _get_ui_scale()
    clamp_right = None
    zone_rect = state.list.list_zone_rect
    if zone_rect:
        clamp_right = zone_rect[0] + zone_rect[2]
    return _vertical_scrollbar_hit(region_x, region_y, state.list.scrollbar, hit_pad, clamp_right)


def _list_h_scrollbar_hit(region_x: int, region_y: int, state: MinimapState) -> bool:
    """Return True when the cursor is over the horizontal type-list scrollbar.

    The hit pad never bleeds past the zone edges, where the resize handle owns
    hover.
    """
    if state.list.h_scroll_max <= 0:
        return False
    hit_pad = SCROLLBAR_HIT_PAD * _get_ui_scale()
    zone_rect = state.list.list_zone_rect
    clamp_top = zone_rect[1] if zone_rect else None
    clamp_bottom = zone_rect[1] + zone_rect[3] if zone_rect else None
    return _horizontal_scrollbar_hit(region_x, region_y, state.list.h_scrollbar, hit_pad, clamp_top, clamp_bottom)


def _apply_list_scroll_drag(
    mouse_x: int, mouse_y: int, grab: float, state: MinimapState, horizontal: bool = False
) -> None:
    """Scroll the type list so the dragged thumb tracks the cursor.

    *grab* is the cursor-to-thumb edge distance captured at press, which keeps
    the grab point stable.
    """
    bar = state.list.h_scrollbar if horizontal else state.list.scrollbar
    scroll_max = state.list.h_scroll_max if horizontal else state.list.scroll_max
    if not bar.track or not bar.thumb or scroll_max <= 0:
        return
    if horizontal:
        track_x, _track_y, track_len, _track_h = bar.track
        thumb_length = bar.thumb[2]
        track_span = max(track_len - thumb_length, 1.0)
        scroll_offset = min(max(mouse_x - grab - track_x, 0.0), track_span)
        state.list.h_scroll = (scroll_offset / track_span) * scroll_max
    else:
        _track_x, track_y, _track_w, track_len = bar.track
        thumb_length = bar.thumb[3]
        track_span = max(track_len - thumb_length, 1.0)
        scroll_offset = min(max(mouse_y + grab - thumb_length - track_y, 0.0), track_span)
        state.list.scroll = (1.0 - scroll_offset / track_span) * scroll_max


def _scrollbar_proximity(mouse_x: int, mouse_y: int, bar: ScrollbarState, inner: tuple[int, int]) -> float:
    """Return the quantized 0..1 factor for how close the cursor is to *bar*.

    The factor is 1.0 inside the track and falls off linearly with the distance to
    the track rect over ``SCROLLBAR_PROXIMITY_RADIUS``, so the bar grows before the
    cursor reaches its gutter. *inner* is the unit direction from the bar into the
    working area: a cursor past the bar's outer face is over the panel border, so
    it leaves the bar at rest instead of growing it from the wrong side.
    Quantizing to ``SCROLLBAR_PROXIMITY_STEPS`` keeps cursor travel within a step
    from costing a redraw.
    """
    track = bar.track
    if not track:
        return 0.0
    track_x, track_y, track_w, track_h = track
    radius = SCROLLBAR_PROXIMITY_RADIUS * _get_ui_scale()
    if radius <= 0.0:
        return 0.0
    inner_x, inner_y = inner
    if inner_x < 0 and mouse_x > track_x + track_w:
        return 0.0
    if inner_x > 0 and mouse_x < track_x:
        return 0.0
    if inner_y < 0 and mouse_y > track_y + track_h:
        return 0.0
    if inner_y > 0 and mouse_y < track_y:
        return 0.0
    offset_x = max(track_x - mouse_x, 0.0, mouse_x - (track_x + track_w))
    offset_y = max(track_y - mouse_y, 0.0, mouse_y - (track_y + track_h))
    distance = (offset_x * offset_x + offset_y * offset_y) ** 0.5
    proximity = min(max(1.0 - distance / radius, 0.0), 1.0)
    return round(proximity * SCROLLBAR_PROXIMITY_STEPS) / SCROLLBAR_PROXIMITY_STEPS


def _map_resize_free_edge(state: MinimapState) -> float:
    """Return the panel edge inset that keeps a scrollbar gutter off the resize band.

    The resize border owns the outer ``HANDLE_THICKNESS`` band on every side, and
    both hit-tests are inclusive, so clamping a gutter exactly on the band's inner
    edge would leave one shared line where the cursor turns into a resize arrow
    and the bar lights up at once. The gutter stops a pixel short of it instead.
    """
    return HANDLE_THICKNESS * _get_ui_scale() + 1.0


def _map_scrollbar_hit(region_x: int, region_y: int, state: MinimapState) -> bool:
    """Return True when the cursor is over the minimap vertical scrollbar gutter.

    The gutter never crosses into the panel edge's resize band.
    """
    hit_pad = SCROLLBAR_HIT_PAD * _get_ui_scale()
    edge = _map_resize_free_edge(state)
    map_x, _map_y, map_w, _map_h = state.view.rect
    clamp_right = map_x + map_w - edge
    return _vertical_scrollbar_hit(region_x, region_y, state.view.scrollbar, hit_pad, clamp_right)


def _map_h_scrollbar_hit(region_x: int, region_y: int, state: MinimapState) -> bool:
    """Return True when the cursor is over the minimap horizontal scrollbar.

    The gutter never crosses into the panel edge's resize band.
    """
    hit_pad = SCROLLBAR_HIT_PAD * _get_ui_scale()
    edge = _map_resize_free_edge(state)
    _map_x, map_y, _map_w, map_h = state.view.rect
    # Keep the whole gutter inside the panel's resize-free area: the
    # horizontal bar hugs the bottom edge, so the pad can reach the bottom
    # resize band otherwise.
    clamp_top = map_y + edge
    clamp_bottom = map_y + map_h - edge
    return _horizontal_scrollbar_hit(region_x, region_y, state.view.h_scrollbar, hit_pad, clamp_top, clamp_bottom)


def _map_track_content_coord(mouse_x: int, mouse_y: int, state: MinimapState, horizontal: bool = False) -> float | None:
    """Return the tree-space coordinate the track pixel maps to.

    The track spans the whole scrollable extent, so a cursor over it maps
    one-to-one onto tree space.
    """
    view = state.view
    track = view.h_scrollbar.track if horizontal else view.scrollbar.track
    bounds = view.tree_bounds
    if not track or (bounds[2] - bounds[0] <= 0) or (bounds[3] - bounds[1] <= 0):
        return None
    if horizontal:
        track_x, _ty, track_len, _th = track
        if track_len <= 0:
            return None
        return bounds[0] + (mouse_x - track_x) / track_len * (bounds[2] - bounds[0])
    _tx, track_y, _tw, track_len = track
    if track_len <= 0:
        return None
    return bounds[1] + (mouse_y - track_y) / track_len * (bounds[3] - bounds[1])


def _pan_map_by(state: MinimapState, delta_x: float, delta_y: float, space=None, region=None) -> tuple[float, float]:
    """Pan the minimap by a delta and return the pan the follow-view clamp rejected.

    A nonzero result means the viewport indicator is pinned against the map
    border, so the caller forwards the rejected delta to the editor viewport.
    The unclamped pan stays in state to keep the gesture cursor-locked; the
    clamp is re-applied passively while drawing.
    """
    pan_before = state.view.pan
    state.view.pan = (pan_before[0] + delta_x, pan_before[1] + delta_y)
    _clamp_pan_to_viewport(space, region, state)
    rejected_x = delta_x - (state.view.pan[0] - pan_before[0])
    rejected_y = delta_y - (state.view.pan[1] - pan_before[1])
    if rejected_x == 0.0 and rejected_y == 0.0:
        return (0.0, 0.0)
    state.view.pan = (pan_before[0] + delta_x, pan_before[1] + delta_y)
    return (rejected_x, rejected_y)


def _map_scroll_page(
    state: MinimapState, direction: float, horizontal: bool = False, space=None, region=None
) -> tuple[float, float]:
    """Pan the minimap by 80% of a window toward *direction* (+1 up/right).

    A trough click steps the view one window toward the click, then the press
    continues as a thumb drag from the stepped position. Returns the pan the
    follow-view clamp rejected, which the caller forwards to the editor.
    """
    view = state.view
    transform = _get_minimap_transform(state, space, region)
    scale = transform[2]
    if scale <= 0:
        return (0.0, 0.0)
    visible_l, visible_b, visible_r, visible_t = _minimap_world_rect(state, view.user_zoom, view.pan)
    window = visible_r - visible_l if horizontal else visible_t - visible_b
    if window <= 0:
        return (0.0, 0.0)
    step = direction * 0.8 * window * scale
    if horizontal:
        return _pan_map_by(state, -step, 0.0, space, region)
    return _pan_map_by(state, 0.0, -step, space, region)


def _map_scroll_grab_at(mouse_x: int, mouse_y: int, state: MinimapState, horizontal: bool = False) -> float:
    """Return the cursor-to-camera edge offset in tree units.

    Captured at press so the drag moves the camera by the same content delta as
    the cursor, whatever the clipped thumb length is.
    """
    coord = _map_track_content_coord(mouse_x, mouse_y, state, horizontal)
    if coord is None:
        return 0.0
    view = state.view
    visible_l, visible_b, _visible_r, _visible_t = _minimap_world_rect(state, view.user_zoom, view.pan)
    return coord - (visible_l if horizontal else visible_b)


def _apply_map_scroll_drag(
    mouse_x: int, mouse_y: int, grab: float, state: MinimapState, space=None, region=None, horizontal: bool = False
) -> None:
    """Pan the minimap so the dragged scrollbar thumb tracks the cursor.

    *grab* is the content offset captured at press, so the thumb and the framed
    view stay in lockstep even while the thumb clips or grows at the bounds.
    """
    coord = _map_track_content_coord(mouse_x, mouse_y, state, horizontal)
    if coord is None:
        return
    view = state.view
    transform = _get_minimap_transform(state, space, region)
    scale = transform[2]
    if scale <= 0:
        return
    tree_cx, tree_cy = transform[3], transform[4]
    visible_l, visible_b, visible_r, visible_t = _minimap_world_rect(state, view.user_zoom, view.pan)
    camera_start = coord - grab
    if horizontal:
        window = visible_r - visible_l
        pan = (tree_cx - (camera_start + window / 2.0)) * scale
        view.pan = (pan, view.pan[1])
    else:
        window = visible_t - visible_b
        pan = (tree_cy - (camera_start + window / 2.0)) * scale
        view.pan = (view.pan[0], pan)


def _apply_map_scroll_drag_with_redirect(
    mouse_x: int,
    mouse_y: int,
    grab: float,
    state: MinimapState,
    space=None,
    region=None,
    horizontal: bool = False,
) -> tuple[float, float]:
    """Pan the minimap from a scrollbar drag and return the pan the clamp rejected.

    The drag is absolute, so a nonzero result is what the cursor asked for
    beyond the map border while ``use_follow_view`` is on: the caller forwards
    it to the editor viewport while the thumb stays pinned to the track end.
    """
    _apply_map_scroll_drag(mouse_x, mouse_y, grab, state, space, region, horizontal)
    # The stored pan may already hold an unclamped value from an earlier event, so
    # the excess is measured against the pan this event asks for, not against it.
    pan_desired = state.view.pan
    _clamp_pan_to_viewport(space, region, state)
    rejected_x = pan_desired[0] - state.view.pan[0]
    rejected_y = pan_desired[1] - state.view.pan[1]
    if rejected_x == 0.0 and rejected_y == 0.0:
        return (0.0, 0.0)
    state.view.pan = pan_desired
    return (rejected_x, rejected_y)
