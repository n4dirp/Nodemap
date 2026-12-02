"""Lay out and paint the quick-filter chip row in the list-zone toolbar."""

import blf
import gpu

from ..core.constants import BUTTON_HOVER_ALPHA, CHIP_GAP, CHIP_HEIGHT, CHIP_PAD_X, TYPE_LIST_FONT_ID
from ..core.list_filter import CHIP_LABELS, FILTER_CHIPS
from ..core.state import MinimapState
from ..core.theme import _alpha_mul
from .gpu_draw import _draw_filled_rounded_rect, _draw_rounded_rect_border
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
    order) are laid out left to right as separate buttons with a gap
    between them. Each chip starts at its label's width plus padding, and
    the kept chips expand in proportion to their label widths to fill the
    zone. Chips that would not
    fit are culled, lowest priority first, so a narrow minimap keeps the
    most useful chips. A zone too narrow for even the first chip reserves
    no band, so the list keeps its full height instead of an empty strip.
    """
    chip_h = _chip_row_height(ui_scale)
    gap = round(CHIP_GAP * ui_scale)
    chip_widths = [_chip_width(CHIP_LABELS[chip], font_id, font_size, ui_scale) for chip in FILTER_CHIPS]

    # Add chips while the row of label-sized chips still fits the zone.
    count = 0
    used = 0.0
    for width in chip_widths:
        next_used = used + count * gap + width
        if next_used > zone_w:
            break
        used = next_used
        count += 1
    if count == 0:
        return 0.0, {}

    # Expand the kept chips to span the zone: the spare width after the gaps
    # is distributed in proportion to each label's width, so wider labels
    # keep more of it. The last chip absorbs the rounding remainder so the
    # row spans exactly zone_x .. zone_x + zone_w.
    free_w = zone_w - (count - 1) * gap
    base_total = sum(chip_widths[:count])
    rects: dict[str, tuple[float, float, float, float]] = {}
    x = zone_x
    for index in range(count):
        width = chip_widths[index] + (free_w - base_total) * chip_widths[index] / base_total
        if index == count - 1:
            width = round(zone_x + zone_w - x)
        width = round(width)
        rects[FILTER_CHIPS[index]] = (x, row_top - chip_h, width, chip_h)
        x += width + gap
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

    Each chip is a standalone regular button: its own rounded fill, border,
    and hover overlay, with a gap to the next chip.
    """
    rects = state.list.chip_rects
    if not rects:
        return

    # The chips share the regular button chrome: the wider fill radius keeps
    # the anti-aliased edge smooth while the border keeps the base radius.
    theme = _resolve_button_theme(colors, master_alpha, ui_scale)

    active_fill = theme.regular_selected
    inactive_fill = theme.regular_bg
    hover_fill = (1.0, 1.0, 1.0, BUTTON_HOVER_ALPHA * master_alpha)
    text_color = theme.regular_text_selected
    inactive_text = _alpha_mul(colors["regular_text"], _INACTIVE_TEXT_ALPHA * master_alpha)

    # Paint all chrome before any label: text drawing resets GPU blending to
    # NONE, which would render later fills and text shadows as solid blocks.
    gpu.state.blend_set("ALPHA")

    for chip, (chip_x, chip_y, chip_w, chip_h) in rects.items():
        active = chip in state.list.chips
        _draw_filled_rounded_rect(
            chip_x,
            chip_y,
            chip_w,
            chip_h,
            theme.fill_radius,
            active_fill if active else inactive_fill,
            mvp=mvp,
        )
        _draw_rounded_rect_border(
            chip_x,
            chip_y,
            chip_w,
            chip_h,
            theme.radius,
            theme.regular_border,
            theme.border_width,
            mvp=mvp,
        )

    for chip, (chip_x, chip_y, chip_w, chip_h) in rects.items():
        active = chip in state.list.chips
        if state.list.hovered_chip != chip or active:
            continue
        _draw_filled_rounded_rect(
            chip_x + 1,
            chip_y + 1,
            chip_w - 2,
            chip_h - 2,
            max(2.0, theme.fill_radius - 1),
            hover_fill,
            mvp=mvp,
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
