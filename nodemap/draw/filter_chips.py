"""Lay out and paint the quick-filter chip row in the list-zone toolbar."""

import blf
import gpu

from ..core.constants import (
    CHIP_GAP,
    CHIP_HEIGHT,
    CHIP_PAD_X,
    CHROME_SHADOW_COLOR,
    CHROME_SHADOW_DROP,
    TYPE_LIST_FONT_ID,
)
from ..core.helpers import _text_cap_height
from ..core.list_filter import CHIP_LABELS, FILTER_CHIPS
from ..core.state import MinimapState
from ..core.theme import _alpha_mul, _color_contrast
from .gpu_draw import _draw_filled_rounded_rect, _draw_rounded_rect_border
from .minimap_buttons import _resolve_button_theme

# Text alpha of an inactive chip label.
_INACTIVE_TEXT_ALPHA: float = 0.7
# Alpha of the edge-fade veil at the cut side of the band, before the
# master opacity is applied.
_FADE_EDGE_ALPHA: float = 1.0
# The veil ramps the panel chrome color in over the cut chips, so it dissolves
# into the list zone instead of darkening the content under it.
_VEIL_COLOR_KEY = "chrome_background"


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
    scroll_x: float,
) -> tuple[float, float, float, dict[str, tuple[float, float, float, float]]]:
    """Return the chip row height, clamped scroll, scroll overflow, and hit rects.

    The chips keep their natural label widths and are laid out left to right as
    separate buttons. While the row overflows the band it scrolls horizontally:
    *scroll_x* is clamped to the overflow and every chip shifts it left.
    """
    chip_h = _chip_row_height(ui_scale)
    gap = round(CHIP_GAP * ui_scale)
    chip_widths = [_chip_width(CHIP_LABELS[chip], font_id, font_size, ui_scale) for chip in FILTER_CHIPS]
    total_w = sum(chip_widths) + (len(chip_widths) - 1) * gap
    scroll_max = max(0.0, total_w - zone_w)
    scroll_x = min(max(scroll_x, 0.0), scroll_max)

    rects: dict[str, tuple[float, float, float, float]] = {}
    x = zone_x - scroll_x
    for chip, width in zip(FILTER_CHIPS, chip_widths):
        rects[chip] = (x, row_top - chip_h, width, chip_h)
        x += width + gap
    return chip_h, scroll_x, scroll_max, rects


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

    Each chip is a standalone button with its own fill, border, and hover
    overlay. The row clips to its band, so chips scrolling off the right edge
    cut cleanly.
    """
    rects = state.list.chip_rects
    band = state.list.chip_band
    if not rects or band is None:
        return

    band_x, band_y, band_w, band_h = band
    # The drop shadow hangs below the row, so the clip carries its depth or the
    # band's bottom edge cuts the shadow away and nothing of it is visible.
    shadow_drop = round(CHROME_SHADOW_DROP * ui_scale)
    row_bottom = int(band_y) - shadow_drop
    row_top = int(band_y + band_h)
    # The scissor state query is missing on some GPU backends; assume the
    # test is off when it cannot be read (the overlay guards the same way).
    scissor_was_active = False
    scissor_old: tuple[int, int, int, int] | None = None
    try:
        scissor_was_active = bool(gpu.state.scissor_test_get())
        if scissor_was_active:
            scissor_old = tuple(gpu.state.scissor_get())
    except AttributeError:
        pass
    if scissor_was_active and scissor_old is not None:
        # Intersect with the minimap-internal scissor the overlay runs under.
        old_x, old_y, old_w, old_h = scissor_old
        clip_x = max(old_x, int(band_x))
        clip_y = max(old_y, row_bottom)
        clip_w = min(old_x + old_w, int(band_x + band_w)) - clip_x
        clip_h = min(old_y + old_h, row_top) - clip_y
    else:
        clip_x, clip_y, clip_w, clip_h = int(band_x), row_bottom, int(band_w), row_top - row_bottom

    # Skip chips fully scrolled off the left edge; the right edge is cut by
    # the scissor below.
    visible_rects = [(chip, rect) for chip, rect in rects.items() if rect[0] + rect[2] > band_x]

    clipped = False
    if clip_w > 0 and clip_h > 0:
        try:
            # Set the rect before enabling the test: scissor_set marks the
            # framebuffer dirty on OpenGL, ensuring the test flush reaches
            # the driver (same workaround as the overlay's scissor helpers).
            gpu.state.scissor_set(clip_x, clip_y, clip_w, clip_h)
            gpu.state.scissor_test_set(True)
            clipped = True
        except AttributeError:
            pass

    try:
        _paint_chips(state, visible_rects, settings, colors, master_alpha, ui_scale, geo, mvp=mvp)
        _paint_edge_fades(state, (band_x, band_y, band_w, band_h), colors, master_alpha, ui_scale, mvp=mvp)
    finally:
        if clipped:
            try:
                if scissor_was_active and scissor_old is not None:
                    gpu.state.scissor_set(*scissor_old)
                    gpu.state.scissor_test_set(True)
                else:
                    gpu.state.scissor_test_set(False)
            except AttributeError:
                pass


def _paint_chips(
    state: MinimapState,
    visible_rects: list[tuple[str, tuple[float, float, float, float]]],
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    geo: dict,
    mvp=None,
) -> None:
    """Paint the chip chrome, hover overlays, and labels for the visible chips."""
    # The chips share the regular button chrome: border on the full rect,
    # then fill inset by border_width with the same radius.
    theme = _resolve_button_theme(colors, master_alpha, ui_scale)

    active_fill = theme.regular_selected
    inactive_fill = theme.regular_bg
    text_color = theme.regular_text_selected
    inactive_text = _alpha_mul(colors["regular_text"], _INACTIVE_TEXT_ALPHA * master_alpha)

    # Paint all chrome before any label: text drawing resets GPU blending to
    # NONE, which would render later fills and text shadows as solid blocks.
    gpu.state.blend_set("ALPHA")

    bw = theme.border_width
    shadow_offset = round(CHROME_SHADOW_DROP * ui_scale)
    shadow_height = shadow_offset
    shadow_color = _alpha_mul(CHROME_SHADOW_COLOR, master_alpha)
    for chip, (chip_x, chip_y, chip_w, chip_h) in visible_rects:
        active = chip in state.list.chips
        hovered = state.list.hovered_chip == chip and not active
        if active:
            fill = active_fill
        elif hovered:
            fill = _color_contrast(inactive_fill, 1.15)
        else:
            fill = inactive_fill
        _draw_filled_rounded_rect(
            chip_x + theme.radius,
            chip_y - shadow_offset,
            chip_w - 2 * theme.radius,
            shadow_height,
            0,
            shadow_color,
            mvp=mvp,
        )
        _draw_rounded_rect_border(
            chip_x,
            chip_y,
            chip_w,
            chip_h,
            theme.radius,
            theme.regular_border,
            bw,
            mvp=mvp,
        )
        _draw_filled_rounded_rect(
            chip_x + bw,
            chip_y + bw,
            chip_w - 2 * bw,
            chip_h - 2 * bw,
            max(0.0, theme.radius - bw),
            fill,
            mvp=mvp,
        )

    font_id = TYPE_LIST_FONT_ID
    font_size = geo["font_size"]
    blf.size(font_id, font_size)
    cap_h = _text_cap_height(font_id, font_size)

    with_shadow = settings.show_text_shadow
    if with_shadow:
        blf.enable(font_id, blf.SHADOW)
        blf.shadow(font_id, 3, 0, 0, 0, 255)
        blf.shadow_offset(font_id, 0, -1)

    for chip, (chip_x, chip_y, chip_w, chip_h) in visible_rects:
        active = chip in state.list.chips
        label = CHIP_LABELS[chip]
        text_w, _text_h = blf.dimensions(font_id, label)
        text_x = round(chip_x + (chip_w - text_w) / 2.0)
        # Center the cap box: chip labels carry no descender, and the baseline
        # offset follows the glyph mass instead of a line box that includes one.
        text_y = round(chip_y + (chip_h - cap_h) / 2.0)
        blf.position(font_id, text_x, text_y, 0)
        blf.color(font_id, *(text_color if active else inactive_text))
        blf.draw(font_id, label)

    if with_shadow:
        blf.disable(font_id, blf.SHADOW)

    # blf restores GPU blending to NONE after drawing text.
    gpu.state.blend_set("ALPHA")


def _paint_edge_fades(
    state: MinimapState,
    band: tuple[float, float, float, float],
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    mvp=None,
) -> None:
    """Paint a gradient veil over the chip row's cut edges while it scrolls.

    The chips float over live minimap content, so the scissor cut cannot simply
    end; the panel chrome color ramps in over the cut chips, which reads as the
    row dissolving into the list zone instead of more content. Only edges that
    are actually cut off are veiled.
    """
    band_x, band_y, band_w, band_h = band
    fade_w = min(round(12.0 * ui_scale), int(band_w))
    if fade_w <= 0 or band_h <= 0:
        return
    scroll_x = state.list.chip_scroll_x
    left_cut = scroll_x > 0.0
    right_cut = scroll_x < state.list.chip_scroll_max - 0.5
    if not (left_cut or right_cut):
        return

    # One strip per pixel: the strength ramp keeps the veil smooth enough
    # at this width, and a half-pixel overlap hides the anti-aliased seams.
    steps = fade_w
    step_w = fade_w / steps
    veil_rgb = colors[_VEIL_COLOR_KEY]
    for cut, origin_x, left_side in ((left_cut, band_x, True), (right_cut, band_x + band_w - fade_w, False)):
        if not cut:
            continue
        for step in range(steps):
            strength = (steps - step) / steps if left_side else (step + 1) / steps
            _draw_filled_rounded_rect(
                origin_x + step * step_w,
                band_y,
                step_w + 0.5,
                band_h,
                0,
                _alpha_mul(veil_rgb, _FADE_EDGE_ALPHA * master_alpha * strength),
                mvp=mvp,
            )
