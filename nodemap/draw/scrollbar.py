"""Provide scrollbar track and thumb drawing for the minimap and type list."""

from typing import Any

import gpu

from ..core.constants import (
    CONTENT_PADDING,
    SCROLLBAR_ALPHA,
    SCROLLBAR_FIT_EPSILON,
    SCROLLBAR_INSET,
    SCROLLBAR_MIN_THUMB,
    SCROLLBAR_THICKNESS,
    SCROLLBAR_THICKNESS_HOVER,
)
from ..core.state import MinimapState
from ..core.theme import _alpha_mul
from .gpu_draw import _draw_filled_rounded_rect, _draw_pill


def _get_scrollbar_style(ui_scale: float) -> tuple[int, int]:
    """Return the shared scrollbar `(thickness, inset)` scaled for the UI."""
    return max(2, int(SCROLLBAR_THICKNESS * ui_scale)), int(SCROLLBAR_INSET * ui_scale)


def _scrollbar_thickness(ui_scale: float, active: bool = False) -> int:
    """Return the scrollbar thumb thickness; expand while hovered or dragged."""
    thick, _ = _get_scrollbar_style(ui_scale)
    if not active:
        return thick
    return max(thick + 1, int(SCROLLBAR_THICKNESS_HOVER * ui_scale))


def _scrollbar_corner_margin(ui_scale: float) -> float:
    """Return the corner clearance that keeps other chrome clear of the minimap scrollbars.

    The vertical bar hugs the right edge and the horizontal bar the bottom
    edge at the same inset, so a single margin works for both corners and
    stays clear even while a bar is hovered and drawn thicker.
    """
    return CONTENT_PADDING * ui_scale + SCROLLBAR_INSET + _scrollbar_thickness(ui_scale, True)


def _scrollbar_track_color(colors: dict, master_alpha: float, active: bool) -> tuple:
    """Return the scrollbar track fill, brightened while hovered or dragged."""
    inner = colors["scroll_inner"]
    alpha = (min(inner[3], 0.15) if not active else max(inner[3], 0.3)) * master_alpha
    return (inner[0], inner[1], inner[2], alpha)


def _draw_scrollbar(
    track_x: float,
    track_y: float,
    track_len: float,
    thumb_x: float,
    thumb_y: float,
    thumb_track_len: float,
    visible_frac: float,
    pos_frac: float,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    active: bool,
    horizontal: bool = False,
    mvp: Any = None,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Draw a scrollbar track background and thumb, returning `(thumb_rect, track_rect)`.

    The track fill brightens while ``active`` (hover or drag), matching the
    type-list and minimap scrollbars. ``track_len`` sizes the background
    along the scroll direction; the thumb slides along
    ``(thumb_x, thumb_y, thumb_track_len)``.
    """
    gpu.state.blend_set("ALPHA")
    thick = _scrollbar_thickness(ui_scale, active)
    fill_color = _scrollbar_track_color(colors, master_alpha, active)

    if horizontal:
        _draw_filled_rounded_rect(track_x, track_y, track_len, thick, thick / 2.0, fill_color, mvp=mvp)
    else:
        _draw_filled_rounded_rect(track_x, track_y, thick, track_len, thick / 2.0, fill_color, mvp=mvp)

    return _draw_scrollbar_thumb(
        thumb_x,
        thumb_y,
        thumb_track_len,
        visible_frac,
        pos_frac,
        colors,
        master_alpha,
        ui_scale,
        horizontal=horizontal,
        active=active,
        mvp=mvp,
    )


def _draw_scrollbar_thumb(
    x: float,
    y: float,
    track_len: float,
    visible_frac: float,
    pos_frac: float,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    horizontal: bool = False,
    active: bool = False,
    pressed: bool = False,
    mvp: Any = None,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Draw a scrollbar thumb pill and return `(thumb_rect, track_rect)`.

    ``visible_frac`` sizes the thumb, ``pos_frac`` slides it along the track.
    """
    thick = _scrollbar_thickness(ui_scale, active)

    if not active:
        color = _alpha_mul(colors["scroll_item"], master_alpha * SCROLLBAR_ALPHA)
    else:
        rgba = colors["scroll_item"]
        if pressed:
            lift = 5.0 / 255.0
            rgba = (
                min(rgba[0] + lift, 1.0),
                min(rgba[1] + lift, 1.0),
                min(rgba[2] + lift, 1.0),
                rgba[3],
            )
        color = _alpha_mul(rgba, master_alpha)

    min_thumb_len = int(SCROLLBAR_MIN_THUMB * ui_scale)
    thumb_len = max(min_thumb_len, int(track_len * visible_frac))
    offset = int((track_len - thumb_len) * min(max(pos_frac, 0.0), 1.0))

    if horizontal:
        _draw_pill(x + offset, y, thumb_len, thick, color, mvp=mvp)
        return (x + offset, y, thumb_len, thick), (x, y, track_len, thick)

    _draw_pill(x, y + offset, thick, thumb_len, color, mvp=mvp)
    return (x, y + offset, thick, thumb_len), (x, y, thick, track_len)


def _draw_minimap_scrollbars(
    state: MinimapState,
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
    content_bounds,
    colors,
    ui_scale,
    master_alpha,
    content_rect: tuple[float, float, float, float] | None = None,
    mvp: Any = None,
) -> None:
    """Draw the interactive minimap scrollbar thumbs when zoomed in.

    ``content_rect`` is the reduced node content area ``(left, bottom, width,
    height)`` already reserved for the type-list zone; both bars confine their
    tracks and thumb math to it. When ``None``, fall back to the full map inner
    rect. The drawn track and thumb rects are recorded on ``state.view`` so the
    modal operator can hit-test, hover, and drag the bars.
    """
    view = state.view
    view.scrollbar.thumb = None
    view.scrollbar.track = None
    view.h_scrollbar.thumb = None
    view.h_scrollbar.track = None

    # Tuck the bars just inside the content rect: the outer CONTENT_PADDING
    # strip belongs to the resize handles, so keep the bars clear of it.
    chrome_inset = CONTENT_PADDING * ui_scale + SCROLLBAR_INSET

    if content_rect is None:
        inner_l = map_x + padding
        inner_b = map_y + padding
        inner_w = map_w - 2 * padding
        inner_h = map_h - 2 * padding
    else:
        inner_l, inner_b, inner_w, inner_h = content_rect
    inner_r = inner_l + inner_w
    inner_t = inner_b + inner_h

    bbox_l, bbox_b, bbox_r, bbox_t = content_bounds
    bbox_w = bbox_r - bbox_l
    bbox_h = bbox_t - bbox_b

    if bbox_w <= 0 or bbox_h <= 0:
        return

    tree_l = tree_center_x + (inner_l - map_anchor_x) / scale
    tree_r = tree_center_x + (inner_r - map_anchor_x) / scale
    tree_b = tree_center_y + (inner_b - map_anchor_y) / scale
    tree_t = tree_center_y + (inner_t - map_anchor_y) / scale

    # The thumb shows the portion of the extent the camera actually covers, so
    # content panned out of view keeps its bar and shortens the thumb. The
    # intersection is only used for sizing; the drag maps the track one-to-one
    # onto the extent, so the grabbed point stays under the cursor while the
    # clipped thumb shrinks or grows.
    v_left = max(bbox_l, min(bbox_r, tree_l))
    v_right = max(bbox_l, min(bbox_r, tree_r))
    v_bottom = max(bbox_b, min(bbox_t, tree_b))
    v_top = max(bbox_b, min(bbox_t, tree_t))

    visible_w = v_right - v_left
    visible_h = v_top - v_bottom
    fits_w = visible_w >= bbox_w - SCROLLBAR_FIT_EPSILON
    fits_h = visible_h >= bbox_h - SCROLLBAR_FIT_EPSILON

    # A scrollbar never disappears while its own drag is active: a follow-view
    # zoom step can grow the camera window past the whole extent, and the bar
    # must stay under the cursor until release.
    drag_v = view.scrollbar.dragging
    drag_h = view.h_scrollbar.dragging
    if not drag_v and not drag_h and fits_w and fits_h:
        return
    show_h = drag_h or not fits_w
    show_v = drag_v or not fits_h

    if show_h:
        if fits_w:
            size_h, frac_h = 1.0, 0.0
        else:
            size_h = visible_w / bbox_w
            frac_h = min(max((v_left - bbox_l) / (bbox_w - visible_w), 0.0), 1.0)
        active = view.h_scrollbar.hovered or view.h_scrollbar.dragging
        track_x = inner_l + chrome_inset
        track_y = map_y + chrome_inset
        track_len = inner_w - 2 * chrome_inset
        view.h_scrollbar.thumb, view.h_scrollbar.track = _draw_scrollbar(
            track_x,
            track_y,
            track_len,
            track_x,
            track_y,
            track_len,
            size_h,
            frac_h,
            colors,
            master_alpha,
            ui_scale,
            active,
            horizontal=True,
            mvp=mvp,
        )

    if show_v:
        if fits_h:
            size_v, frac_v = 1.0, 0.0
        else:
            size_v = visible_h / bbox_h
            frac_v = min(max((v_bottom - bbox_b) / (bbox_h - visible_h), 0.0), 1.0)
        active = view.scrollbar.hovered or view.scrollbar.dragging
        bar_thickness = _scrollbar_thickness(ui_scale, active)
        track_x = map_x + map_w - chrome_inset - bar_thickness
        track_y = inner_b + chrome_inset
        track_len = inner_h - 2 * chrome_inset
        view.scrollbar.thumb, view.scrollbar.track = _draw_scrollbar(
            track_x,
            track_y,
            track_len,
            track_x,
            track_y,
            track_len,
            size_v,
            frac_v,
            colors,
            master_alpha,
            ui_scale,
            active,
            mvp=mvp,
        )
