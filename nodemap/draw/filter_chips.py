"""Lay out and paint the quick-filter chip row in the list-zone toolbar."""

import blf
import gpu

from ..core.constants import CHIP_GAP, CHIP_PAD_V, CHIP_PAD_X, TYPE_LIST_FONT_ID
from ..core.list_filter import CHIP_LABELS, FILTER_CHIPS
from ..core.state import MinimapState
from ..core.theme import _alpha_mul
from .gpu_draw import _draw_filled_rounded_rect, _draw_rounded_rect_border

# Text alpha of an inactive chip label.
_INACTIVE_TEXT_ALPHA: float = 0.7


def _chip_row_height(line_h: float, ui_scale: float) -> float:
    """Return the height of the chip row for the current line height."""
    return round(line_h + 2 * CHIP_PAD_V * ui_scale)


def _chip_width(label: str, font_id: int, font_size: int, ui_scale: float) -> float:
    """Return the pill width of a chip label, padding included."""
    blf.size(font_id, font_size)
    return round(blf.dimensions(font_id, label)[0] + 2 * CHIP_PAD_X * ui_scale)


def _layout_filter_chips(
    font_id: int,
    font_size: int,
    line_h: float,
    zone_x: float,
    zone_w: float,
    row_top: float,
    ui_scale: float,
) -> tuple[float, dict[str, tuple[float, float, float, float]]]:
    """Return the chip row height and the hit rects of the chips that fit.

    Chips are packed left to right in priority order (Selected, In View,
    Muted, Unlinked) and stop at the zone's right edge, so a narrow minimap
    keeps the most useful chips instead of clipping them.
    """
    chip_h = _chip_row_height(line_h, ui_scale)
    gap = round(CHIP_GAP * ui_scale)
    right = zone_x + zone_w
    cursor = zone_x
    rects: dict[str, tuple[float, float, float, float]] = {}

    for chip in FILTER_CHIPS:
        width = _chip_width(CHIP_LABELS[chip], font_id, font_size, ui_scale)
        if cursor + width > right:
            break
        rects[chip] = (cursor, row_top - chip_h, width, chip_h)
        cursor += width + gap

    # A zone too narrow for even the first chip reserves no band, so the
    # list keeps its full height instead of showing an empty strip.
    return (chip_h if rects else 0.0), rects


def _draw_filter_chips(
    state: MinimapState,
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    geo: dict,
    mvp=None,
) -> None:
    """Paint the quick-filter chips and their active state."""
    rects = state.list.chip_rects
    if not rects:
        return

    font_id = TYPE_LIST_FONT_ID
    font_size = geo["font_size"]
    blf.size(font_id, font_size)
    _, line_h = blf.dimensions(font_id, "Ay")

    radius = colors["node_roundness"] * ui_scale
    border_width = 0.5 * ui_scale

    active_fill = _alpha_mul(colors["outliner_selected_highlight"], master_alpha)
    active_border = _alpha_mul(colors["regular_selected"], 0.8 * master_alpha)
    inactive_border = _alpha_mul(colors["background_border"], 0.8 * master_alpha)
    hover_fill = (1.0, 1.0, 1.0, 0.03 * master_alpha)
    text_color = _alpha_mul(colors["outliner_text"], master_alpha)
    inactive_text = _alpha_mul(colors["outliner_text"], _INACTIVE_TEXT_ALPHA * master_alpha)

    with_shadow = settings.show_text_shadow
    if with_shadow:
        blf.enable(font_id, blf.SHADOW)
        blf.shadow(font_id, 3, 0, 0, 0, 255)
        blf.shadow_offset(font_id, 0, -1)

    gpu.state.blend_set("ALPHA")

    for chip, (chip_x, chip_y, chip_w, chip_h) in rects.items():
        active = chip in state.list.chips
        hovered = state.list.hovered_chip == chip and not active

        if active:
            _draw_filled_rounded_rect(chip_x, chip_y, chip_w, chip_h, radius, active_fill, mvp=mvp)
        elif hovered:
            _draw_filled_rounded_rect(chip_x, chip_y, chip_w, chip_h, radius, hover_fill, mvp=mvp)

        _draw_rounded_rect_border(
            chip_x,
            chip_y,
            chip_w,
            chip_h,
            radius,
            active_border if active else inactive_border,
            border_width,
            mvp=mvp,
        )

        label = CHIP_LABELS[chip]
        text_w, _text_h = blf.dimensions(font_id, label)
        text_x = round(chip_x + (chip_w - text_w) / 2.0)
        text_y = round(chip_y + (chip_h - line_h) / 2.0)
        blf.position(font_id, text_x, text_y, 0)
        blf.color(font_id, *(text_color if active else inactive_text))
        blf.draw(font_id, label)

    if with_shadow:
        blf.disable(font_id, blf.SHADOW)

    # blf restores GPU blending to NONE after drawing text.
    gpu.state.blend_set("ALPHA")
