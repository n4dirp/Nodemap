"""Lay out and paint the quick-filter chip row in the list-zone toolbar."""

import blf
import gpu

from ..core.buttons import _row_hover_geometry, _row_radii
from ..core.constants import BUTTON_HOVER_ALPHA, CHIP_HEIGHT, CHIP_PAD_X, TYPE_LIST_FONT_ID
from ..core.list_filter import CHIP_LABELS, FILTER_CHIPS
from ..core.state import MinimapState
from ..core.theme import _alpha_mul
from .gpu_draw import (
    _draw_filled_rounded_rect,
    _draw_filled_rounded_rect_varying,
    _draw_rounded_rect_border_varying_sides,
)
from .minimap_buttons import _resolve_button_theme

# Text alpha of an inactive chip label.
_INACTIVE_TEXT_ALPHA: float = 0.7


def _chip_row_height(ui_scale: float) -> float:
    """Return the height of the chip row for the current interface scale."""
    return round(CHIP_HEIGHT * ui_scale)


def _chip_width(label: str, font_id: int, font_size: int, ui_scale: float) -> float:
    """Return the width of a chip label, padding included."""
    blf.size(font_id, font_size)
    return round(blf.dimensions(font_id, label)[0] + 2 * CHIP_PAD_X * ui_scale)


def _layout_filter_chips(
    font_id: int,
    font_size: int,
    zone_x: float,
    zone_w: float,
    row_top: float,
    ui_scale: float,
) -> tuple[float, dict[str, tuple[float, float, float, float]]]:
    """Return the chip row height and the hit rects of the chips that fit.

    The visible chips (In View, Muted, Unlinked, Selected, in priority
    order) split the zone width evenly, edge to edge, so the row always
    spans the full toolbar width. Chips that would fall below their label's
    minimum width are culled, lowest priority first, so a narrow minimap
    keeps the most useful chips. A zone too narrow for even the first chip
    reserves no band, so the list keeps its full height instead of an empty
    strip.
    """
    chip_h = _chip_row_height(ui_scale)
    min_widths = [_chip_width(CHIP_LABELS[chip], font_id, font_size, ui_scale) for chip in FILTER_CHIPS]
    cursor = 0
    count = 0
    for min_width in min_widths:
        if cursor + min_width > zone_w:
            break
        cursor += min_width
        count += 1
    if count == 0:
        return 0.0, {}

    # Even split across the full zone width; the last chip absorbs the
    # rounding remainder so the row spans exactly zone_x .. zone_x + zone_w.
    base_w = round(zone_w / count)
    rects: dict[str, tuple[float, float, float, float]] = {}
    x = zone_x
    for index in range(count):
        width = base_w if index < count - 1 else round(zone_w - index * base_w)
        rects[FILTER_CHIPS[index]] = (x, row_top - chip_h, width, chip_h)
        x += width
    return chip_h, rects


def _draw_filter_chips(
    state: MinimapState,
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    geo: dict,
    mvp=None,
) -> None:
    """Paint the quick-filter chips and their active state.

    The chips form one combined row like the frame buttons: edge to edge,
    only the row's external corners round, and each seam is stroked once.
    """
    rects = state.list.chip_rects
    if not rects:
        return

    # The row shares the regular button chrome: the wider fill radius keeps
    # the anti-aliased edge smooth while the border keeps the base radius.
    theme = _resolve_button_theme(colors, master_alpha, ui_scale)

    active_fill = theme.regular_selected
    inactive_fill = theme.regular_bg
    hover_fill = (1.0, 1.0, 1.0, BUTTON_HOVER_ALPHA * master_alpha)
    text_color = theme.regular_text_selected
    inactive_text = _alpha_mul(colors["regular_text"], _INACTIVE_TEXT_ALPHA * master_alpha)

    ordered = list(rects)
    count = len(ordered)

    # Paint all chrome before any label: text drawing resets GPU blending to
    # NONE, which would render later fills and text shadows as solid blocks.
    gpu.state.blend_set("ALPHA")

    # Row shadow, matching the frame-row chrome.
    if count > 1:
        shadow_color = (0, 0, 0, 0.15 * master_alpha)
        row_x = rects[ordered[0]][0]
        row_y = rects[ordered[0]][1]
        row_w = sum(rects[chip][2] for chip in ordered)
        _draw_filled_rounded_rect(
            row_x + theme.radius, row_y - 1, row_w - 2 * theme.radius, 1, 0, shadow_color, mvp=mvp
        )

    for index, chip in enumerate(ordered):
        chip_x, chip_y, chip_w, chip_h = rects[chip]
        active = chip in state.list.chips
        fill_radii = _row_radii(index, count, theme.fill_radius)
        _draw_filled_rounded_rect_varying(
            chip_x, chip_y, chip_w, chip_h, fill_radii, active_fill if active else inactive_fill, mvp=mvp
        )
        border_radii = _row_radii(index, count, theme.radius)
        _draw_rounded_rect_border_varying_sides(
            chip_x,
            chip_y,
            chip_w,
            chip_h,
            border_radii,
            theme.regular_border,
            theme.border_width,
            skip_left=index > 0,
            mvp=mvp,
        )

    for index, chip in enumerate(ordered):
        active = chip in state.list.chips
        if state.list.hovered_chip != chip or active:
            continue
        chip_x, chip_y, chip_w, chip_h = rects[chip]
        hover_radius = max(2.0, theme.fill_radius - 1)
        hover_x, hover_width, hover_radii = _row_hover_geometry(chip_x, chip_w, index, count, hover_radius)
        _draw_filled_rounded_rect_varying(
            hover_x, chip_y + 1, hover_width, chip_h - 2, hover_radii, hover_fill, mvp=mvp
        )

    font_id = TYPE_LIST_FONT_ID
    font_size = geo["font_size"]
    blf.size(font_id, font_size)
    _, line_h = blf.dimensions(font_id, "Ay")

    with_shadow = settings.show_text_shadow
    if with_shadow:
        blf.enable(font_id, blf.SHADOW)
        blf.shadow(font_id, 3, 0, 0, 0, 255)
        blf.shadow_offset(font_id, 0, -1)

    for chip, (chip_x, chip_y, chip_w, chip_h) in rects.items():
        active = chip in state.list.chips
        label = CHIP_LABELS[chip]
        text_w, _text_h = blf.dimensions(font_id, label)
        text_x = round(chip_x + (chip_w - text_w) / 2.0)
        # The line box carries the font descent, so the no-descender chip
        # labels sit 1px low without the optical correction the search text uses.
        text_y = round(chip_y + (chip_h - line_h) / 2.0) + 1
        blf.position(font_id, text_x, text_y, 0)
        blf.color(font_id, *(text_color if active else inactive_text))
        blf.draw(font_id, label)

    if with_shadow:
        blf.disable(font_id, blf.SHADOW)

    # blf restores GPU blending to NONE after drawing text.
    gpu.state.blend_set("ALPHA")
