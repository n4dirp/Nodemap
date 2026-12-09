"""Provide an interactive node-type list zone and scrollbar drawing."""

import math
import time
from functools import partial
from typing import Any

import blf
import gpu
from gpu_extras.batch import batch_for_shader

from ..core.constants import (
    BUTTON_ICON_SIZE,
    BUTTON_SIZE,
    CHIP_HEIGHT,
    CHROME_OUTLINE_DIM,
    CHROME_SHADOW_COLOR,
    CHROME_SHADOW_DROP,
    CONTENT_PADDING,
    ELEMENT_GAP,
    LIST_COUNT_GAP,
    LIST_PAD_X,
    LIST_SWATCH,
    LIST_SWATCH_GAP,
    OUTLINE_WIDTH,
    SCROLLBAR_INSET,
    SCROLLBAR_THICKNESS_HOVER,
    SEARCH_BAR_MAX_WIDTH,
    SEARCH_BAR_MIN_WIDTH,
    SEARCH_ICON_GAP,
    SEARCH_ICON_INSET,
    TEXT_SHADOW_NONE,
    TYPE_LIST_ANIM_AWAIT_TIMEOUT,
    TYPE_LIST_FONT_ID,
    TYPE_LIST_FONT_SIZE,
    TYPE_LIST_MIN_LABEL_W,
    TYPE_LIST_ROW_HEIGHT_OFFSET,
)
from ..core.helpers import (
    _get_type_list_width,
    _schedule_list_anim_redraw,
    _text_cap_height,
    marquee_rect,
)
from ..core.list_filter import (
    _ROW_CHILD,
    _ROW_HEADER,
    CHIP_IN_VIEW,
    TRAIT_FRAME,
    TRAIT_MUTED,
    TRAIT_UNLINKED,
    _iter_type_list_layout,
    filter_chip_nodes,
    filter_type_list,
    flat_type_nodes,
    iter_flat_list_layout,
    match_span,
    narrow_by_chips,
    normalize_query,
)
from ..core.state import MinimapState
from ..core.theme import (
    _COLOR_TAG_TO_THEME_ATTR,
    _alpha_mul,
    _color_contrast,
    _srgb_to_linear,
    _theme_rgba,
)
from .batch_build import _create_quad_indices
from .filter_chips import _draw_filter_chips, _layout_filter_chips
from .gpu_draw import (
    _draw_dashes,
    _draw_filled_rounded_rect,
    _draw_filled_rounded_rect_clipped,
    _draw_rounded_rect_border,
    _draw_tinted_image,
    _get_batch_rect_border_shader,
    _get_batch_rect_shader,
    apply_text_shadow,
)
from .icon_textures import _get_chevron_texture, _get_clear_texture, _get_search_texture
from .minimap_buttons import ButtonLayout, _paint_buttons, _resolve_button_theme
from .scrollbar import _draw_scrollbar, _scrollbar_grow, _scrollbar_thickness

_DEFAULT_ENTRY = ("", 0.0, 1)

# State suffixes appended to list row labels so muted and unlinked nodes stay
# recognizable while their minimap tint alone would not tell them apart.
_MUTED_SUFFIX = " [M]"
_UNLINKED_SUFFIX = " [U]"

# Caret width in the search bar, in ui_scale units.
_CARET_WIDTH: float = 2.0


def _node_state_suffix(traits: int) -> str:
    """Return the state suffix for a node's compile-time trait flags."""
    suffix = ""
    if traits & TRAIT_MUTED:
        suffix += _MUTED_SUFFIX
    # Frames are unlinked by nature, so the flag would be noise on every frame.
    if traits & TRAIT_UNLINKED and not traits & TRAIT_FRAME:
        suffix += _UNLINKED_SUFFIX
    return suffix


def _common_group_traits(label: str, count: int, children: dict, traits: dict) -> int:
    """Return the trait flags shared by every node in a type group.

    A group header only shows a state when all of its nodes carry it.
    """
    names = children.get(label, ())
    if not names:
        return 0
    if count <= 1:
        return traits.get(names[0], 0)
    common = traits.get(names[0], 0)
    for name in names[1:]:
        common &= traits.get(name, 0)
    return common


def _node_is_selected(meta_by_name: dict, node_name: str) -> bool:
    """Return True when compile-time metadata marks *node_name* as selected."""
    meta = meta_by_name.get(node_name)
    return bool(meta[2]) if meta is not None else False


# ---------------------------------------------------------------------------
# Type-list width animation
# ---------------------------------------------------------------------------


def _step_list_width(state: MinimapState, settings, panel_w: float, panel_h: float, ui_scale: float) -> None:
    """Advance the animated type-list zone extent for this frame.

    The zone placement and extent resolve against the panel size the toggle is
    heading to, never against the previous frame's rect, so both are final on
    the frame the list toggles.
    """
    from ..geo.transforms import _list_placement

    state.list.list_placement = _list_placement(panel_w, panel_h, str(getattr(settings, "type_list_position", "AUTO")))

    target_width = _get_type_list_width(settings, state, panel_w, ui_scale, TYPE_LIST_FONT_SIZE, panel_h)

    # During an interactive width drag, the live pixel width wins.
    if state.list.dragging_width is not None:
        state.list.list_width = state.list.dragging_width
        return

    if not state.list.anim_active:
        if target_width != state.list.list_width:
            # The panel size and content rect follow the zone extent, so a
            # snapped toggle (Reduce Motion, or animations off) still needs a
            # re-bake for the new geometry.
            state.list.list_width = target_width
            state.cache._batches_dirty = True
        return

    if state.list.anim_target < 0:
        if target_width > 0:
            state.list.anim_target = target_width
            state.list.anim_start = time.perf_counter()
        elif time.perf_counter() - state.list.anim_start > TYPE_LIST_ANIM_AWAIT_TIMEOUT:
            state.list.anim_active = False
            state.list.list_width = target_width
            state.cache._batches_dirty = True
            return
        else:
            state.list.list_width = state.list.anim_from
            _schedule_list_anim_redraw(state)
            return

    progress = min(
        (time.perf_counter() - state.list.anim_start) / max(state.list.anim_duration, 1e-4),
        1.0,
    )
    opening = state.list.anim_target >= state.list.anim_from
    eased = 1.0 - (1.0 - progress) ** 3 if opening else progress**3
    new_width = state.list.anim_from + (state.list.anim_target - state.list.anim_from) * eased

    if progress >= 1.0:
        new_width = state.list.anim_target

    # Apply every animation step exactly: the panel size follows the extent,
    # and the framed view is re-fitted from the eased geometry each frame, so
    # the round trip is exact instead of accumulating a residue per toggle.
    state.list.list_width = new_width

    if progress >= 1.0:
        # Settle on the final geometry: flag one re-bake so the batches are
        # culled against the settled panel rect even when the last eased step
        # already matched it (the draw consumes the flag this same frame).
        state.cache._batches_dirty = True
        state.list.anim_active = False
    else:
        _schedule_list_anim_redraw(state)


# ---------------------------------------------------------------------------
# Cache build / bake
# ---------------------------------------------------------------------------


def _type_list_cache_key(
    state: MinimapState,
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
) -> tuple:
    """Return the invalidation key for cached layout and swatch batch."""
    palette = tuple(
        _theme_rgba(f"node_editor.{attr}", colors["node_backdrop"])[:3] for attr in _COLOR_TAG_TO_THEME_ATTR.values()
    )

    tree_version = state.shared.tree_version if state.shared is not None else 0
    tree_id = state.shared.tree_ptr if state.shared is not None else None

    # The viewport rect joins the key only while In View is active. Quantizing
    # it to a tree-unit grid keeps a slow pan to one rebuild per grid step
    # instead of one per frame.
    chips = frozenset(state.list.chips)
    view_key = None
    if CHIP_IN_VIEW in chips and state.list.view_rect is not None:
        view_key = tuple(round(value / 16.0) for value in state.list.view_rect)

    return (
        tree_id,
        tree_version,
        settings.type_list_sort,
        getattr(settings, "use_group_by_type", True),
        settings.show_node_colors,
        settings.show_type_colors,
        frozenset(state.list.expanded),
        state.list.search_query,
        settings.search_exact_match,
        settings.search_case_sensitive,
        settings.search_labels_only,
        chips,
        view_key,
        ui_scale,
        master_alpha,
        tuple(colors["node_backdrop"]),
        tuple(colors["outliner_text"]),
        tuple(colors["node_outline"]),
        palette,
    )


def _build_type_list_cache(
    state: MinimapState,
    settings,
    key: tuple,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
) -> None:
    """Build cached entries, row layout, entry map, and baked glyph batch.

    Per-node display metadata comes from the compile-time ``type_node_meta``
    table, never from live node proxies: a node deleted while the minimap is
    open would otherwise leave a dangling proxy here that crashes Blender at the
    C level on the next draw.
    """
    tree_data = state.tree_data() or {}
    type_stats = tree_data.get("type_stats") or {}

    font_id = TYPE_LIST_FONT_ID
    font_size = int(TYPE_LIST_FONT_SIZE * ui_scale)
    blf.size(font_id, font_size)

    children = tree_data.get("type_nodes") or {}
    search_terms = tree_data.get("type_search_terms") or None
    exact_match = settings.search_exact_match
    case_sensitive = settings.search_case_sensitive
    labels_only = bool(getattr(settings, "search_labels_only", False))
    meta_by_name = tree_data.get("type_node_meta") or {}
    traits = tree_data.get("type_node_traits") or {}

    # Quick-filter chips narrow the same inputs the query stage consumes, so
    # counts, groups, and child rows compose without touching the matcher.
    keep = filter_chip_nodes(
        children,
        state.list.chips,
        traits,
        tree_data.get("type_node_bounds") or {},
        state.list.view_rect,
    )
    if keep is not None:
        type_stats, children = narrow_by_chips(type_stats, children, keep)

    # Publish the corner match count for the node-count text: the nodes the
    # filters keep, In View included. The cache key carries the quantized view
    # rect while In View is active, so a pan keeps the count in step with the
    # rows. None while no filter is on (no parenthetical in the corner text).
    has_filter = keep is not None or bool(state.list.search_query.strip())

    # Header tints read the narrowed set: a chip must not show a group as
    # selected because of nodes it filters out.
    selected_counts = {
        label: sum(1 for name in names if _node_is_selected(meta_by_name, name)) for label, names in children.items()
    }

    use_group_by_type = bool(getattr(settings, "use_group_by_type", True))

    _, line_h = blf.dimensions(font_id, "Ay")
    row_h = line_h + TYPE_LIST_ROW_HEIGHT_OFFSET * ui_scale

    if not use_group_by_type:
        nodes = flat_type_nodes(
            children,
            state.list.search_query,
            search_terms=search_terms,
            exact_match=exact_match,
            case_sensitive=case_sensitive,
            labels_only=labels_only,
        )
        state.list.matched_count = len(nodes) if has_filter else None
        rows = tuple(iter_flat_list_layout(nodes, row_h))

        widest_child = 0.0
        for _kind, label, node_name, _local_y in rows:
            text_w = blf.dimensions(font_id, _child_label_text(node_name, meta_by_name, label, traits))[0]
            widest_child = max(widest_child, text_w)

        state.cache.list_key = key
        state.cache.list_entries = []
        state.cache.list_effective_expanded = set()
        state.cache.list_children = children
        state.cache.list_filtered_children = {}

        state.cache.list_layout = {
            "font_size": font_size,
            "line_h": line_h,
            "row_h": row_h,
            "widest_count": 0.0,
            "widest_header_count": 0.0,
            "widest_header_plain": 0.0,
            "widest_child": widest_child,
            "rows": rows,
            "total_h": len(rows) * row_h,
            "header_local_bottom": {},
            "entry_map": {},
            "selected_counts": selected_counts,
        }

        state.cache.list_swatches_batch = None
        state.cache.list_swatches_border_batch = None

        _bake_list_glyph_batch(
            state,
            settings,
            colors,
            master_alpha,
            ui_scale,
            row_h,
            rows,
            {},
        )
        return

    visible, effective_expanded, filtered_children = filter_type_list(
        type_stats,
        children,
        state.list.expanded,
        state.list.search_query,
        search_terms=search_terms,
        exact_match=exact_match,
        case_sensitive=case_sensitive,
        labels_only=labels_only,
    )
    state.list.matched_count = sum(count for _label, count in visible) if has_filter else None

    effective_expanded = effective_expanded or set()
    filtered_children = filtered_children or {}

    # While searching, preserve search/match order.
    if not state.list.search_query.strip():
        if settings.type_list_sort == "NAME":
            visible.sort(key=lambda label_count: label_count[0].lower())
        else:
            visible.sort(key=lambda label_count: (-label_count[1], label_count[0]))

    entries: list[tuple[str, str, float, int]] = []
    entry_map: dict[str, tuple[str, float, int]] = {}
    widest_count = 0.0

    for label, display_count in visible:
        count_text = str(display_count)
        count_width = blf.dimensions(font_id, count_text)[0]
        widest_count = max(widest_count, count_width)

        full_count = type_stats.get(label, display_count)
        entries.append((label, count_text, count_width, full_count))
        entry_map[label] = (count_text, count_width, full_count)

    # Build the canonical row layout once.
    rows = tuple(
        _iter_type_list_layout(
            entries,
            filtered_children,
            effective_expanded,
            row_h,
        )
    )

    header_local_bottom = {label: local_y - row_h for kind, label, _node_name, local_y in rows if kind == _ROW_HEADER}

    widest_header_count = 0.0
    widest_header_plain = 0.0
    widest_child = 0.0
    for kind, label, node_name, _local_y in rows:
        if kind == _ROW_HEADER:
            full_count = entry_map.get(label, _DEFAULT_ENTRY)[2]
            text = _type_header_text(label, full_count, filtered_children, meta_by_name, traits)
            width = blf.dimensions(font_id, text)[0]
            if full_count > 1:
                widest_header_count = max(widest_header_count, width)
            else:
                widest_header_plain = max(widest_header_plain, width)
        else:
            widest_child = max(
                widest_child,
                blf.dimensions(font_id, _child_label_text(node_name, meta_by_name, label, traits))[0],
            )

    state.cache.list_key = key
    state.cache.list_entries = entries
    state.cache.list_effective_expanded = effective_expanded
    state.cache.list_children = children
    state.cache.list_filtered_children = filtered_children

    state.cache.list_layout = {
        "font_size": font_size,
        "line_h": line_h,
        "row_h": row_h,
        "widest_count": widest_count,
        "widest_header_count": widest_header_count,
        "widest_header_plain": widest_header_plain,
        "widest_child": widest_child,
        "rows": rows,
        "total_h": len(rows) * row_h,
        "header_local_bottom": header_local_bottom,
        "entry_map": entry_map,
        "selected_counts": selected_counts,
    }

    state.cache.list_swatches_batch = None
    state.cache.list_swatches_border_batch = None

    _bake_list_glyph_batch(
        state,
        settings,
        colors,
        master_alpha,
        ui_scale,
        row_h,
        rows,
        entry_map,
    )


def _bake_list_glyph_batch(
    state: MinimapState,
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    row_h: float,
    rows: tuple,
    entry_map: dict,
) -> None:
    """Bake static swatches into one batched rect pass and record chevron slots."""
    tree_data = state.tree_data() or {}
    type_colors = tree_data.get("type_colors") or {}
    type_node_colors = tree_data.get("type_node_colors") or {}
    children = state.cache.list_filtered_children or state.cache.list_children or {}

    show_type_colors = settings.show_type_colors and settings.show_node_colors

    # Ungrouped rows have no header chevron, so their swatch takes the
    # chevron slot while the text starts at the header column.
    flat = not bool(getattr(settings, "use_group_by_type", True))

    expanded = state.cache.list_effective_expanded or state.list.expanded

    pad_x = LIST_PAD_X * ui_scale
    swatch = LIST_SWATCH * ui_scale
    swatch_gap = LIST_SWATCH_GAP * ui_scale
    icon_col_x = swatch + swatch_gap
    swatch_col_x = icon_col_x if show_type_colors else 0.0

    swatch_border_color = _srgb_to_linear(_alpha_mul(colors["node_outline"], 0.5 * master_alpha))
    swatch_border_w = 0.25 * ui_scale

    chevrons: list[tuple[float, float, bool]] = []

    pos: list = []
    uv: list = []
    half_size: list = []
    radius: list = []
    vertex_color: list = []
    quads = 0

    b_pos: list = []
    b_uv: list = []
    b_half_size: list = []
    b_radius: list = []
    b_vertex_color: list = []
    b_line_width: list = []
    b_quads = 0

    def _push_quad(x: float, y: float, w: float, h: float, r: float, color) -> None:
        nonlocal quads

        half_w, half_h = w / 2, h / 2
        corners = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
        uvs = ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h))

        for (px, py), (ux, uy) in zip(corners, uvs):
            pos.append((px, py, 0.0))
            uv.append((ux, uy))
            half_size.append((half_w, half_h))
            radius.append(r)
            vertex_color.append(_srgb_to_linear(color))

        quads += 1

    def _push_border_quad(x: float, y: float, w: float, h: float, r: float, color) -> None:
        nonlocal b_quads

        half_w, half_h = w / 2, h / 2
        corners = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
        uvs = ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h))

        for (px, py), (ux, uy) in zip(corners, uvs):
            b_pos.append((px, py, 0.0))
            b_uv.append((ux, uy))
            b_half_size.append((half_w, half_h))
            b_radius.append(r)
            b_vertex_color.append(color)
            b_line_width.append(swatch_border_w)

        b_quads += 1

    for kind, label, node_name, local_y in rows:
        x = pad_x

        if kind == _ROW_HEADER:
            if entry_map.get(label, _DEFAULT_ENTRY)[2] > 1:
                chevrons.append((pad_x + swatch / 2.0, local_y - row_h / 2.0, label in expanded))

            if show_type_colors:
                header_color = _header_type_color(
                    label,
                    children,
                    type_node_colors,
                    type_colors,
                    colors,
                )

                swatch_y = round(local_y - (row_h + swatch) / 2.0)

                _push_quad(
                    x + icon_col_x,
                    swatch_y,
                    swatch,
                    swatch,
                    swatch / 3.0,
                    _alpha_mul(header_color, master_alpha),
                )
                _push_border_quad(
                    x + icon_col_x,
                    swatch_y,
                    swatch,
                    swatch,
                    swatch / 3.0,
                    swatch_border_color,
                )

        else:
            if show_type_colors:
                node_color = type_node_colors.get(label, {}).get(
                    node_name,
                    type_colors.get(label, colors["node_backdrop"]),
                )

                swatch_y = local_y - (row_h + swatch) / 2.0
                swatch_x = x if flat else x + icon_col_x + swatch_col_x

                _push_quad(
                    swatch_x,
                    swatch_y,
                    swatch,
                    swatch,
                    swatch / 3.0,
                    _alpha_mul(node_color, master_alpha),
                )
                _push_border_quad(
                    swatch_x,
                    swatch_y,
                    swatch,
                    swatch,
                    swatch / 3.0,
                    swatch_border_color,
                )

    state.cache.list_chevrons = tuple(chevrons)

    if quads == 0:
        state.cache.list_swatches_batch = None
        return

    shader = _get_batch_rect_shader()

    state.cache.list_swatches_batch = batch_for_shader(
        shader,
        "TRIS",
        {
            "pos": pos,
            "uv": uv,
            "halfSize": half_size,
            "radius": radius,
            "color": vertex_color,
        },
        indices=_create_quad_indices(quads),
    )

    if b_quads:
        state.cache.list_swatches_border_batch = batch_for_shader(
            _get_batch_rect_border_shader(),
            "TRIS",
            {
                "pos": b_pos,
                "uv": b_uv,
                "halfSize": b_half_size,
                "radius": b_radius,
                "color": b_vertex_color,
                "lineWidth": b_line_width,
            },
            indices=_create_quad_indices(b_quads),
        )


def _draw_list_glyph_batch(state: MinimapState, zone_x: float, view_y: float, h_scroll: float = 0.0) -> None:
    """Draw the baked swatch batch under a `(zone_x, view_y)` translate."""
    batch = state.cache.list_swatches_batch
    border_batch = state.cache.list_swatches_border_batch
    if batch is None and border_batch is None:
        return

    gpu.matrix.push()
    try:
        gpu.matrix.translate((zone_x - h_scroll, view_y))

        mvp = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()

        if batch is not None:
            shader = _get_batch_rect_shader()
            shader.bind()
            shader.uniform_float("ModelViewProjectionMatrix", mvp)
            batch.draw(shader)

        if border_batch is not None:
            border_shader = _get_batch_rect_border_shader()
            border_shader.bind()
            border_shader.uniform_float("ModelViewProjectionMatrix", mvp)
            border_batch.draw(border_shader)
    finally:
        gpu.matrix.pop()


def _draw_list_chevrons(
    state: MinimapState,
    zone_x: float,
    view_y: float,
    h_scroll: float,
    color,
    ui_scale: float,
) -> None:
    """Draw tinted expand/collapse icon textures at the baked chevron slots."""
    chevrons = state.cache.list_chevrons
    if not chevrons:
        return

    draw_size = BUTTON_ICON_SIZE * ui_scale
    half_draw = draw_size / 2.0

    gpu.matrix.push()
    try:
        gpu.matrix.translate((zone_x - h_scroll, view_y))

        mvp = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()

        for cx, cy, is_expanded in chevrons:
            texture = _get_chevron_texture(is_expanded)
            if texture is None:
                continue
            _draw_tinted_image(cx - half_draw, cy - half_draw, draw_size, texture, color, mvp=mvp)
    finally:
        gpu.matrix.pop()


# ---------------------------------------------------------------------------
# Pure label / layout / text helpers
# ---------------------------------------------------------------------------


def _header_type_color(
    label: str,
    children: dict,
    node_colors: dict,
    type_colors: dict,
    colors: dict,
) -> tuple:
    """Return the header swatch color: first child node color, then fallbacks."""
    child_names = children.get(label) or ()
    if child_names:
        first_color = node_colors.get(label, {}).get(child_names[0])
        if first_color is not None:
            return first_color

    return type_colors.get(label, colors["node_backdrop"])


def _header_is_fully_active(
    label: str,
    full_count: int,
    selected_count: int,
    type_active: str | None,
) -> bool:
    """Return True when a header row should render in its active state.

    A header is active only for itself, or when every child of the type is
    selected and one of them is active.
    """
    return label == type_active and selected_count >= full_count


def _type_header_parts(
    label: str,
    count: int,
    children: dict,
    meta_by_name: dict,
    traits: dict | None = None,
) -> tuple[str, str]:
    """Return header text split into its label and its state suffix."""
    text = label
    names = children.get(label, ())

    if count == 1 and names:
        meta = (meta_by_name or {}).get(names[0])
        if meta is not None:
            node_label, tree_name = meta[0], meta[1]
            if node_label and node_label != label:
                text = f"{label} ({node_label})"
            elif tree_name and tree_name != label:
                text = f"{label} ({tree_name})"

    return text, _node_state_suffix(_common_group_traits(label, count, children, traits or {}))


def _type_header_text(
    label: str,
    count: int,
    children: dict,
    meta_by_name: dict,
    traits: dict | None = None,
) -> str:
    """Return full header text, appending the lone node's title and shared states."""
    text, suffix = _type_header_parts(label, count, children, meta_by_name, traits)
    return text + suffix


def _child_label_parts(
    node_name: str,
    meta_by_name: dict,
    type_label: str = "",
    traits: dict | None = None,
) -> tuple[str, str]:
    """Return child row text split into its label and its state suffix."""
    meta = (meta_by_name or {}).get(node_name)
    if meta is None:
        text = node_name
    else:
        label, tree_name = meta[0], meta[1]
        if label and label != tree_name and label != type_label:
            text = f"{node_name} ({label})"
        elif tree_name:
            text = tree_name
        else:
            text = node_name

    return text, _node_state_suffix((traits or {}).get(node_name, 0))


def _child_label_text(
    node_name: str,
    meta_by_name: dict,
    type_label: str = "",
    traits: dict | None = None,
) -> str:
    """Return full child row text, appending the title and node states when they add information."""
    text, suffix = _child_label_parts(node_name, meta_by_name, type_label, traits)
    return text + suffix


def _active_node_name(meta_by_name: dict | None) -> str | None:
    """Return the active node name from compile-time meta, or None when no node is active."""
    for name, meta in (meta_by_name or {}).items():
        if meta is not None and meta[3]:
            return name
    return None


def _type_label_for_node(children: dict, node_name: str) -> str | None:
    """Return the type label containing *node_name*, or None when absent."""
    for label, names in (children or {}).items():
        if node_name in names:
            return label
    return None


def _follow_target_row(rows: tuple, node_name: str, type_label: str | None) -> float | None:
    """Return the ``local_y`` of the row to reveal for a node: its child row, else its type header."""
    header_y = None
    for kind, label, row_name, local_y in rows:
        if kind == _ROW_HEADER and label == type_label:
            header_y = local_y
        elif kind == _ROW_CHILD and row_name == node_name:
            return local_y
    return header_y


def _reveal_scroll(
    scroll: float,
    local_y: float,
    row_h: float,
    view_top: float,
    view_bottom: float,
    scroll_max: float,
) -> float:
    """Return the scroll offset revealing the row at *local_y*, adjusted minimally and clamped."""
    slot_top = view_top + scroll + local_y
    slot_bottom = slot_top - row_h
    if slot_bottom < view_bottom:
        scroll += view_bottom - slot_bottom
    elif slot_top > view_top:
        scroll -= slot_top - view_top
    return min(max(scroll, 0.0), max(scroll_max, 0.0))


def _prepare_follow_expansion(state: MinimapState, settings, tree_data: dict | None) -> bool:
    """Track the active node and expand its type on change for follow mode.

    The expansion feeds the cache key below, so rows rebuild in this same draw
    and the scroll step can reveal the node immediately.
    """
    if not bool(getattr(settings, "use_follow_active", False)):
        state.list.followed_active = None
        state.list.follow_pending = None
        return False
    meta = tree_data.get("type_node_meta") if tree_data else None
    active_name = _active_node_name(meta)
    if active_name == state.list.followed_active:
        return False
    state.list.followed_active = active_name
    state.list.follow_pending = active_name
    if active_name is None or state.list.search_query.strip() or not bool(getattr(settings, "use_group_by_type", True)):
        return False
    children = tree_data.get("type_nodes") if tree_data else None
    type_label = _type_label_for_node(children or {}, active_name)
    if type_label is None:
        return False
    names = (children or {}).get(type_label, ())
    if len(names) > 1 and type_label not in state.list.expanded:
        state.list.expanded.add(type_label)
        return True
    return False


def _draw_expand_guide_line(x: float, top: float, height: float, ui_scale: float, color, mvp: Any = None) -> None:
    """Draw a vertical guide under the expand icon, spanning child rows."""
    t = max(1.0, 1.0 * ui_scale)
    _draw_filled_rounded_rect(x - t / 2, top - height, t, height, t / 2, color, mvp=mvp)


def _draw_text_with_match(
    font_id,
    x: float,
    y: float,
    text: str,
    base_color,
    match_color,
    norm_query: str,
    case_sensitive: bool = False,
) -> None:
    """Draw text with the first normalized-query match highlighted."""
    start = match_span(norm_query, text, case_sensitive) if norm_query else -1

    if start < 0:
        blf.position(font_id, x, y, 0)
        blf.color(font_id, *base_color)
        blf.draw(font_id, text)
        return

    end = start + len(norm_query)

    if start > 0:
        blf.position(font_id, x, y, 0)
        blf.color(font_id, *base_color)
        blf.draw(font_id, text[:start])

    match_x = x + blf.dimensions(font_id, text[:start])[0]
    blf.position(font_id, match_x, y, 0)
    blf.color(font_id, *match_color)
    blf.draw(font_id, text[start:end])

    if end < len(text):
        after_x = x + blf.dimensions(font_id, text[:end])[0]
        blf.position(font_id, after_x, y, 0)
        blf.color(font_id, *base_color)
        blf.draw(font_id, text[end:])


def _draw_search_clear_button(
    rect,
    hovered: bool,
    colors: dict,
    master_alpha: float,
) -> None:
    """Draw the clear-query (X) icon inside the search pill."""
    clear_x, clear_y, clear_size, _ = rect

    texture = _get_clear_texture()
    if texture is None:
        return

    icon_color = _alpha_mul(
        colors["search_text"] if not hovered else colors["search_text_selected"],
        master_alpha,
    )

    # blf restores GPU blending to NONE after drawing text, and this icon is
    # painted after the search text, so re-enable it for the masked texture.
    gpu.state.blend_set("ALPHA")

    _draw_tinted_image(clear_x, clear_y, clear_size, texture, icon_color)


def _draw_search_icon(
    x: float,
    y: float,
    size: float,
    color,
    ui_scale: float,
) -> None:
    """Draw the search icon texture tinted with *color*."""
    texture = _get_search_texture()
    if texture is None:
        return
    _draw_tinted_image(x, y, size, texture, color)


# ---------------------------------------------------------------------------
# Type-list draw pipeline: geometry, fills, text, scrollbar
# ---------------------------------------------------------------------------


def _clear_list_interaction(state: MinimapState) -> None:
    """Reset hover, scroll, search, row visibility, and match-count state."""
    state.list.matched_count = None
    state.list.hovered_type_label = None
    state.list.hovered_list_row = None
    state.interaction.hovered_node_id = None
    state.list.scrollbar.hovered = False
    state.list.scrollbar.thumb = None
    state.list.scrollbar.track = None
    state.list.h_scrollbar.hovered = False
    state.list.h_scrollbar.thumb = None
    state.list.h_scrollbar.track = None
    state.list.list_zone_rect = None
    state.list.list_view_rect = None
    state.list.search_rect = None
    state.list.search_clear_rect = None
    state.list.search_clear_hovered = False
    state.list.search_hovered = False
    state.list.chip_rects = {}
    state.list.chip_row_h = 0.0
    state.list.chip_scroll_x = 0.0
    state.list.chip_scroll_max = 0.0
    state.list.chip_band = None
    state.list.hovered_chip = None
    state.list.visible_row_keys = []
    state.list.visible_row_index_map = {}


def _resolve_child_state(meta_by_name, node_name):
    """Return `(is_active, is_selected)` for a child row from compile-time meta."""
    meta = (meta_by_name or {}).get(node_name)
    if meta is None:
        return False, False
    return bool(meta[3]), bool(meta[2])


def _paint_toolbar_buttons(
    toolbar_rects: dict,
    state: MinimapState,
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    mvp: Any = None,
) -> None:
    """Paint the list-zone toolbar buttons with the shared button chrome."""
    # Standalone buttons only: no shared rows or slots, so the row metrics
    # are unused and the nominal button size is enough.
    layout = ButtonLayout(rects=toolbar_rects, rows=[], slots={}, size=BUTTON_SIZE * ui_scale)
    theme = _resolve_button_theme(colors, master_alpha, ui_scale)
    _paint_buttons(layout, theme, state, settings, ui_scale, master_alpha, mvp=mvp)


def _list_zone_has_focus(state: MinimapState) -> bool:
    """Return True while the cursor works over the type-list rows.

    Covers a hover over the row viewport plus the list gestures that run in it (width
    drag, row scrollbar drags, middle-drag row scroll, focused search), so the
    zone outline stays lit while one of them is in flight.
    """
    list_state = state.list
    return (
        list_state.hovered_list_zone
        or list_state.list_gesture_active
        or list_state.dragging_width is not None
        or list_state.search_focused
        or list_state.scrollbar.dragging
        or list_state.h_scrollbar.dragging
    )


def _compute_zone_geometry(
    state: MinimapState,
    settings,
    layout: dict,
    expanded: set,
    row_gap: float,
    row_gap_half: float,
    row_draw_h: float,
    map_x: float,
    map_y: float,
    map_w: float,
    map_h: float,
    padding: float,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    mvp: Any = None,
) -> dict:
    """Compute list zone metrics and draw the zone background.

    The zone sits along the left edge ("LEFT") or across the top edge
    ("TOP") of the minimap depending on ``state.list.list_placement``.
    """
    font_size = layout["font_size"]
    row_h = layout["row_h"]
    line_h = layout["line_h"]
    widest_count = layout["widest_count"]
    widest_header_count = layout.get("widest_header_count", 0.0)
    widest_header_plain = layout.get("widest_header_plain", 0.0)
    widest_child = layout.get("widest_child", 0.0)
    total_h = layout["total_h"]
    header_local_bottom = layout["header_local_bottom"]

    pad_x = LIST_PAD_X * ui_scale
    swatch = LIST_SWATCH * ui_scale
    swatch_gap = LIST_SWATCH_GAP * ui_scale
    count_gap = LIST_COUNT_GAP * ui_scale
    icon_col_x = swatch + swatch_gap
    row_pad_v = ui_scale

    children = state.cache.list_filtered_children or state.cache.list_children or {}

    handle_pad = CONTENT_PADDING * ui_scale
    zone_x = map_x + handle_pad

    # Toolbar row along the zone top: the list toggle at the left edge, the
    # type-list options button at the right edge, and the search pill between
    # them. Buttons match the row buttons: a full BUTTON_SIZE box, so the
    # drawn box equals the hit rect. While the list occupies the top strip,
    # the move grip joins the options button at the right edge, keeping it
    # in the panel's top-right corner.
    toolbar_h = BUTTON_SIZE * ui_scale
    toolbar_gap = ELEMENT_GAP * ui_scale
    interactive = bool(getattr(settings, "use_interactive", False))
    show_toggle = interactive and bool(getattr(settings, "show_list_toggle_button", True))
    show_options = interactive and bool(getattr(settings, "show_type_list_menu_button", True))
    show_grip = interactive and state.list.list_placement == "TOP" and bool(getattr(settings, "show_move_button", True))
    search_h = toolbar_h

    if state.list.list_placement == "TOP":
        # Full-width strip pinned to the top edge; the height is the animated
        # extent and the button row sits beneath it while the map fills the
        # bottom.
        zone_h = min(state.list.list_width, map_h - 2 * handle_pad)
        zone_y = round(map_y + map_h - handle_pad - zone_h)
        zone_w = map_w - 2 * handle_pad
    else:
        zone_w = map_x + padding + state.list.list_width - zone_x
        zone_h = map_h - 2 * handle_pad
        zone_y = round(map_y + map_h - zone_h - handle_pad)
    state.list.list_zone_rect = (zone_x, zone_y, zone_w, zone_h)

    # Flush with the zone top: the same CONTENT_PADDING offset from the map
    # edge as the header buttons and the list panel below.
    toolbar_top = zone_y + zone_h
    toolbar_bottom = toolbar_top - toolbar_h
    search_bottom = toolbar_bottom
    search_draw_h = max(0.0, search_h)
    cap_h = _text_cap_height(TYPE_LIST_FONT_ID, font_size)
    search_pad_v = round((search_draw_h - cap_h) / 2.0) if search_h > 0 else 0

    # The toolbar floats above the panel: keep an ELEMENT_GAP space between
    # its bottom edge and the list background so the minimap shows through.
    # The quick-filter chips (when enabled) occupy that band as a second row,
    # pushing the list background down by their height.
    chip_top = toolbar_bottom - toolbar_gap
    chip_h = 0.0
    chip_rects: dict[str, tuple[float, float, float, float]] = {}
    show_chips = bool(getattr(settings, "show_filter_chips", True))
    if show_chips and state.list.list_placement == "TOP":
        # A short top strip hides the chips first so the toolbar and at least
        # one list row still fit instead of spilling into the minimap below.
        chip_need = round(CHIP_HEIGHT * ui_scale)
        if zone_h < toolbar_h + 2 * toolbar_gap + row_h + chip_need:
            show_chips = False
    if show_chips:
        # The chips keep fixed widths; the row scrolls horizontally while it
        # overflows the band, so carry the previous offset through the layout
        # and let it clamp against the new overflow.
        chip_h, scroll_x, scroll_max, chip_rects = _layout_filter_chips(
            TYPE_LIST_FONT_ID,
            font_size,
            zone_x,
            zone_w,
            chip_top,
            ui_scale,
            state.list.chip_scroll_x,
        )
        state.list.chip_scroll_x = scroll_x
        state.list.chip_scroll_max = scroll_max
        state.list.chip_band = (zone_x, chip_top - chip_h, zone_w, chip_h)
    else:
        state.list.chip_scroll_x = 0.0
        state.list.chip_scroll_max = 0.0
        state.list.chip_band = None
    state.list.chip_rects = chip_rects
    state.list.chip_row_h = chip_h
    content_top = chip_top - (chip_h + toolbar_gap if chip_h > 0 else 0.0)

    # Toolbar buttons anchor to the zone edges; the search pill fills the
    # span between them (the full zone width when it is alone). Right-side
    # buttons pack from the corner: the grip first, then the options button.
    # In a tight toolbar, right chrome that would overlap the toggle is
    # hidden (options first, then grip), and the search pill hides below
    # its minimum width instead of collapsing onto the buttons.
    left_w = toolbar_h if show_toggle else 0.0
    if show_options:
        right_w = toolbar_h * (2 if show_grip else 1) + (toolbar_gap if show_grip else 0.0)
        if left_w + toolbar_gap + right_w > zone_w:
            show_options = False
    if show_grip and left_w + toolbar_gap + toolbar_h > zone_w:
        show_grip = False
    toolbar_rects: dict[str, tuple[float, float, float, float]] = {}
    if show_toggle:
        toolbar_rects["LIST"] = (zone_x, toolbar_bottom, toolbar_h, toolbar_h)
    right_cursor = zone_x + zone_w
    if show_grip:
        right_cursor -= toolbar_h
        toolbar_rects["DRAG"] = (right_cursor, toolbar_bottom, toolbar_h, toolbar_h)
    if show_options:
        # Keep the shared toolbar gap between the grip and the options
        # button; without the grip the options button sits in the corner.
        right_cursor -= toolbar_h + (toolbar_gap if show_grip else 0.0)
        toolbar_rects["LIST_MENU"] = (right_cursor, toolbar_bottom, toolbar_h, toolbar_h)
    search_left = zone_x + toolbar_h + toolbar_gap if show_toggle else zone_x
    search_right = (right_cursor - toolbar_gap) if (show_grip or show_options) else right_cursor
    span = search_right - search_left
    if span < SEARCH_BAR_MIN_WIDTH * ui_scale:
        # Too narrow to keep: hiding the pill (search_w of 0 clears its
        # hit rect below) also drops any stale focus and hover state.
        search_x = 0.0
        search_w = 0.0
        search_draw_h = 0.0
        state.list.search_focused = False
        state.list.search_hovered = False
        state.list.search_clear_hovered = False
    else:
        search_w = min(span, SEARCH_BAR_MAX_WIDTH * ui_scale)
        if state.list.list_placement == "TOP":
            # Center on the panel rather than the gap between the toolbar
            # buttons, clamping into the free span when space is tight.
            panel_center = map_x + map_w / 2.0
            centered_x = panel_center - search_w / 2.0
            search_x = round(min(max(centered_x, search_left), search_right - search_w))
        else:
            search_x = round(search_left + (span - search_w) / 2.0)

    zone_radius = colors["node_roundness"] * ui_scale
    panel_h = max(content_top - zone_y, 0.0)

    if panel_h > 0:
        # The drop shadow hangs below the panel by the shared chrome depth, so it
        # reads the same at every interface scale.
        shadow_drop = round(CHROME_SHADOW_DROP * ui_scale)
        _draw_filled_rounded_rect(
            zone_x + zone_radius,
            zone_y - shadow_drop,
            zone_w - 2 * zone_radius,
            shadow_drop,
            0,
            _alpha_mul(CHROME_SHADOW_COLOR, master_alpha),
            mvp=mvp,
        )
        _draw_filled_rounded_rect(
            zone_x,
            zone_y,
            zone_w,
            panel_h,
            zone_radius * 1.2,
            _alpha_mul(colors["outliner_back"], master_alpha),
            mvp=mvp,
        )

        border_color = _alpha_mul(colors["background_border"], master_alpha)
        if not _list_zone_has_focus(state):
            border_color = _alpha_mul(border_color, CHROME_OUTLINE_DIM)
        _draw_rounded_rect_border(
            zone_x,
            zone_y,
            zone_w,
            panel_h,
            zone_radius,
            border_color,
            OUTLINE_WIDTH * ui_scale,
            mvp=mvp,
        )

    # 1px breathing room between the panel top edge and the first row.
    view_top = content_top - row_pad_v + 1 - ui_scale
    view_bottom = zone_y + row_pad_v + 1
    view_h = max(view_top - view_bottom, row_h)
    state.list.list_view_rect = (zone_x, view_bottom, zone_w, view_top - view_bottom)

    header_slot_bottom = {
        label: view_top + state.list.scroll + local_bottom for label, local_bottom in header_local_bottom.items()
    }

    show_type_colors = settings.show_type_colors and settings.show_node_colors
    swatch_col_x = icon_col_x if show_type_colors else 0.0
    content_x = zone_x + pad_x

    count_right = zone_x + zone_w - pad_x - 4 * ui_scale
    label_x = content_x + icon_col_x + swatch_col_x

    show_counts = count_right - widest_count - count_gap - label_x >= TYPE_LIST_MIN_LABEL_W * ui_scale

    label_max_width = max(
        0.0,
        (count_right - widest_count - count_gap if show_counts else count_right) - label_x,
    )

    flat_list = not bool(getattr(settings, "use_group_by_type", True))
    child_label_x = label_x - icon_col_x if flat_list else label_x + icon_col_x
    header_full_avail = max(0.0, count_right - label_x)
    header_count_avail = max(0.0, header_full_avail - widest_count - count_gap) if show_counts else header_full_avail
    child_avail = max(0.0, count_right - child_label_x)
    over_plain = widest_header_plain - header_full_avail
    over_count = widest_header_count - header_count_avail
    over_child = widest_child - child_avail
    h_scroll_max = max(0.0, over_plain, over_count, over_child)
    state.list.h_scroll = min(max(state.list.h_scroll, 0.0), h_scroll_max)
    state.list.h_scroll_max = h_scroll_max

    # The horizontal bar overlays the bottom of the view, so extend the
    # vertical scroll range by its band while it is present; the last row
    # can then scroll fully clear of it.
    bar_inset = int(SCROLLBAR_INSET * ui_scale)
    h_bar_reserve = int(SCROLLBAR_THICKNESS_HOVER) + 2 * bar_inset if h_scroll_max > 0 else 0

    scroll_max = max(0.0, total_h - view_h + h_bar_reserve)
    state.list.scroll = min(max(state.list.scroll, 0.0), scroll_max)
    state.list.scroll_max = scroll_max

    if over_child >= over_plain and over_child >= over_count:
        h_view_w = child_avail
        h_content_w = widest_child
    elif over_count >= over_plain:
        h_view_w = header_count_avail
        h_content_w = widest_header_count
    else:
        h_view_w = header_full_avail
        h_content_w = widest_header_plain

    # Center the cap box in the drawn row band: the row height keeps the
    # "Ay" line box so descender-bearing labels still fit, but the baseline
    # follows the glyph mass, which carries no descender of its own.
    text_y_off = round((row_draw_h - cap_h) / 2)

    text_color = _alpha_mul(colors["outliner_text"], master_alpha)
    dim_color = _alpha_mul(colors["outliner_text"], 0.6 * master_alpha)
    count_color = _alpha_mul(colors["outliner_text"], 0.4 * master_alpha)
    selection_color = _alpha_mul(colors["outliner_selected_object"], master_alpha)
    active_color = _alpha_mul(colors["outliner_active_object"], master_alpha)
    match_color = _alpha_mul(colors["outliner_match"], master_alpha)

    selection_fill_color = _alpha_mul(colors["outliner_selected_highlight"], master_alpha)
    active_fill_color = _alpha_mul(colors["outliner_active"], master_alpha)
    active_border_color = (1, 1, 1, 0.05 * master_alpha)

    tree_data = state.tree_data() or {}
    type_colors = tree_data.get("type_colors") or {}
    type_node_colors = tree_data.get("type_node_colors") or {}
    type_node_traits = tree_data.get("type_node_traits") or {}
    type_selected_counts = layout.get("selected_counts")
    if type_selected_counts is None:
        type_selected_counts = tree_data.get("type_selected_counts") or {}
    type_active = tree_data.get("type_active_label")

    hover_color = (1, 1, 1, 0.02 * master_alpha)

    pill_x = zone_x + 2 * ui_scale
    pill_w = zone_w - 4 * ui_scale

    if search_w > 0:
        state.list.search_rect = (search_x, search_bottom, search_w, search_h)
    else:
        state.list.search_rect = None

    search_text_x = search_x + SEARCH_ICON_INSET * ui_scale

    if state.list.search_query and search_w > 0:
        # The clear glyph uses the shared icon size and its own hit rect, so
        # centering it in the pill once keeps it aligned at any interface scale.
        clear_size = round(BUTTON_ICON_SIZE * ui_scale)
        clear_x = round(search_x + search_w - clear_size - 4 * ui_scale)
        clear_y = round(search_bottom + (search_h - clear_size) / 2)
        state.list.search_clear_rect = (clear_x, clear_y, clear_size, clear_size)
    else:
        state.list.search_clear_rect = None
        state.list.search_clear_hovered = False

    # Clips only the search section (fills and text); padded by 1px so the
    # flush pill's border stroke is not cut at the zone edges. The bottom pad
    # also carries the drop shadow, which hangs below the pill by its own depth.
    shadow_drop = round(CHROME_SHADOW_DROP * ui_scale)
    zone_scissor = (
        int(search_x - 1),
        int(search_bottom) - shadow_drop,
        max(0, int(search_w + 2)),
        max(0, int(search_h + 1 + shadow_drop)),
    )

    view_scissor = (
        int(zone_x + 1),
        int(view_bottom),
        max(0, int(zone_w - 2)),
        max(0, int(view_top - view_bottom)),
    )

    return {
        "font_size": font_size,
        "row_h": row_h,
        "line_h": line_h,
        "widest_count": widest_count,
        "expanded": expanded,
        "row_draw_h": row_draw_h,
        "swatch": swatch,
        "swatch_gap": swatch_gap,
        "icon_col_x": icon_col_x,
        "children": children,
        "total_h": total_h,
        "zone_x": zone_x,
        "zone_w": zone_w,
        "zone_y": zone_y,
        "zone_h": zone_h,
        "search_draw_h": search_draw_h,
        "search_pad_v": search_pad_v,
        "search_pill_y": search_bottom,
        "view_top": view_top,
        "view_bottom": view_bottom,
        "view_h": view_h,
        "scroll_max": scroll_max,
        "h_scroll": state.list.h_scroll,
        "h_scroll_max": h_scroll_max,
        "h_view_w": h_view_w,
        "h_content_w": h_content_w,
        "header_slot_bottom": header_slot_bottom,
        "show_type_colors": show_type_colors,
        "content_x": content_x,
        "count_right": count_right,
        "label_x": label_x,
        "label_max_width": label_max_width,
        "show_counts": show_counts,
        "text_y_off": text_y_off,
        "text_color": text_color,
        "dim_color": dim_color,
        "count_color": count_color,
        "selection_color": selection_color,
        "active_color": active_color,
        "match_color": match_color,
        "selection_fill_color": selection_fill_color,
        "active_fill_color": active_fill_color,
        "active_border_color": active_border_color,
        "type_colors": type_colors,
        "type_node_colors": type_node_colors,
        "type_node_traits": type_node_traits,
        "type_selected_counts": type_selected_counts,
        "type_active": type_active,
        "hover_color": hover_color,
        "pill_x": pill_x,
        "pill_w": pill_w,
        "search_x": search_x,
        "search_w": search_w,
        "search_text_x": search_text_x,
        "toolbar_rects": toolbar_rects,
        "zone_scissor": zone_scissor,
        "view_scissor": view_scissor,
    }


def _draw_list_marquee(
    state: MinimapState,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    mvp: Any = None,
) -> None:
    """Draw the type-list marquee box while a row drag selects across the rows."""
    start = state.list.marquee_start
    end = state.list.marquee_end
    clip_rect = state.list.list_view_rect
    if not state.list.marquee_active or start is None or end is None or clip_rect is None:
        return
    rect_x, rect_y, rect_w, rect_h = marquee_rect(start, end)
    if rect_w < 1 or rect_h < 1:
        return
    clip_x, clip_y, clip_w, clip_h = clip_rect
    # The active-node color, so the box reads like the node editor's own pick.
    base_color = colors["node_active"]
    fill_color = _alpha_mul(base_color, 0.05 * master_alpha)
    border_color = _alpha_mul(base_color, master_alpha)
    border_width = 0.5 * ui_scale
    dash = 4.0 * ui_scale

    _draw_filled_rounded_rect_clipped(
        rect_x, rect_y, rect_w, rect_h, 0.0, fill_color, clip_x, clip_y, clip_w, clip_h, 0.0, mvp=mvp
    )
    # The dashed outline follows the box clipped to the row viewport, so a drag
    # that travels over the toolbar or out of the list keeps its border inside
    # the rows.
    visible_x = max(rect_x, clip_x)
    visible_y = max(rect_y, clip_y)
    visible_w = min(rect_x + rect_w, clip_x + clip_w) - visible_x
    visible_h = min(rect_y + rect_h, clip_y + clip_h) - visible_y
    if visible_w < 1 or visible_h < 1:
        return
    right = visible_x + visible_w
    top = visible_y + visible_h
    points = [
        (visible_x, visible_y, 0.0),
        (right - 1, visible_y, 0.0),
        (right - 1, top - 1, 0.0),
        (visible_x, top - 1, 0.0),
        (visible_x, visible_y, 0.0),
    ]
    _draw_dashes(points, dash, dash, border_color, line_width=border_width, mvp=mvp)


def _draw_list_fills(
    state: MinimapState,
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    geo: dict,
    visible_rows: list,
    entry_map: dict,
    header_has_visible: set,
    mvp: Any = None,
) -> None:
    """Draw search pill, zebra bands, row fills, guides, and hit rects."""
    pill_x = geo["pill_x"]
    pill_w = geo["pill_w"]
    row_draw_h = geo["row_draw_h"]
    row_h = geo["row_h"]

    active_fill_color = geo["active_fill_color"]
    active_border_color = geo["active_border_color"]

    selection_fill_color = geo["selection_fill_color"]
    hover_color = geo["hover_color"]

    type_active = geo["type_active"]
    type_selected_counts = geo["type_selected_counts"]

    content_x = geo["content_x"]
    swatch = geo["swatch"]
    swatch_gap = geo["swatch_gap"]
    h_scroll = geo.get("h_scroll", 0.0)

    children = geo["children"]
    expanded = geo["expanded"]

    type_colors = geo["type_colors"]
    type_node_colors = geo["type_node_colors"]
    show_type_colors = geo["show_type_colors"]

    zone_scissor = geo["zone_scissor"]
    view_scissor = geo["view_scissor"]

    search_pill_y = geo["search_pill_y"]
    search_draw_h = geo["search_draw_h"]
    search_x = geo["search_x"]
    search_w = geo["search_w"]
    header_slot_bottom = geo["header_slot_bottom"]
    view_top = geo["view_top"]
    view_bottom = geo["view_bottom"]

    # Bind the frame MVP once instead of recomposing it per row rect.
    fill = partial(_draw_filled_rounded_rect, mvp=mvp)
    border = partial(_draw_rounded_rect_border, mvp=mvp)
    guide = partial(_draw_expand_guide_line, mvp=mvp)
    header_color = _header_type_color

    radius = colors["node_roundness"] * ui_scale
    active_border_w = OUTLINE_WIDTH * ui_scale

    row_alternate_color = _alpha_mul(colors["outliner_row_alternate"], 0.2 * master_alpha)

    hovered = state.list.hovered_type_label
    hovered_child = state.list.hovered_list_row

    if search_draw_h > 0:
        gpu.state.scissor_set(*zone_scissor)

        shadow_offset = round(CHROME_SHADOW_DROP * ui_scale)
        shadow_height = shadow_offset
        _draw_filled_rounded_rect(
            search_x + radius,
            search_pill_y - shadow_offset,
            search_w - 2 * radius,
            shadow_height,
            0,
            _alpha_mul(CHROME_SHADOW_COLOR, master_alpha),
            mvp=mvp,
        )

        search_bw = OUTLINE_WIDTH * ui_scale
        base_fill = (
            _alpha_mul(colors["search_background_selected"], master_alpha)
            if state.list.search_focused
            else _alpha_mul(colors["search_background"], master_alpha)
        )
        if state.list.search_hovered and not state.list.search_focused:
            pill_fill_color = _color_contrast(base_fill, 1.15)
        else:
            pill_fill_color = base_fill

        # Border first on the full rect, then fill inset by border_width
        # with the same radius — both elements share the same roundness.
        border(
            search_x,
            search_pill_y,
            search_w,
            search_draw_h,
            radius,
            _alpha_mul(colors["search_text_outline"], master_alpha),
            search_bw,
        )
        fill(
            search_x + search_bw,
            search_pill_y + search_bw,
            search_w - 2 * search_bw,
            search_draw_h - 2 * search_bw,
            max(0.0, radius - search_bw),
            pill_fill_color,
        )

        gpu.state.scissor_set(*view_scissor)

    # Zebra bands, aligned to the row grid and extended across the full view
    # instead of stopping at the last item row.
    if row_h > 0:
        y0 = view_top + state.list.scroll
        top_idx = -math.floor(state.list.scroll / row_h)
        band_top = y0 + top_idx * row_h
        gap_half = round((row_h - row_draw_h) / 2.0)

        while band_top - row_h < view_top and band_top > view_bottom:
            if top_idx & 1:
                fill(pill_x, round(band_top - row_h + gap_half), pill_w, row_draw_h, 0.0, row_alternate_color)
            band_top -= row_h
            top_idx -= 1

    header_rects = []
    toggle_rects = {}

    for (
        kind,
        label,
        _node_name,
        slot_bottom,
        _row_idx,
        draw_y,
        _child_active,
        _child_selected,
    ) in visible_rows:
        if kind != _ROW_HEADER:
            continue

        full_count = entry_map.get(label, _DEFAULT_ENTRY)[2]
        selected_count = type_selected_counts.get(label, 0)
        is_active = _header_is_fully_active(label, full_count, selected_count, type_active)

        if is_active:
            fill(pill_x, draw_y, pill_w, row_draw_h, radius, active_fill_color)
        elif selected_count > 0:
            fill(pill_x, draw_y, pill_w, row_draw_h, radius, selection_fill_color)

        if hovered == label:
            fill(pill_x, draw_y, pill_w, row_draw_h, radius, hover_color)

        if is_active:
            border(pill_x, draw_y, pill_w, row_draw_h, radius, active_border_color, active_border_w)

        header_rects.append((pill_x, slot_bottom, pill_w, row_h, label))

        if full_count > 1:
            toggle_rects[label] = (content_x - h_scroll, slot_bottom, swatch + swatch_gap, row_h)

    state.list.row_rects = header_rects
    state.list.toggle_rects = toggle_rects

    child_rects = []

    for (
        kind,
        label,
        node_name,
        slot_bottom,
        _row_idx,
        draw_y,
        child_active,
        child_selected,
    ) in visible_rows:
        if kind != _ROW_CHILD:
            continue

        if child_active:
            fill(pill_x, draw_y, pill_w, row_draw_h, radius, active_fill_color)
        elif child_selected:
            fill(pill_x, draw_y, pill_w, row_draw_h, radius, selection_fill_color)

        if child_active:
            border(pill_x, draw_y, pill_w, row_draw_h, radius, active_border_color, active_border_w)

        if hovered_child == (label, node_name):
            fill(pill_x, draw_y, pill_w, row_draw_h, radius, hover_color)

        child_rects.append((pill_x, slot_bottom, pill_w, row_h, label, node_name))

    state.list.node_rects = child_rects

    # Expand guide lines (on top of the row fills). Only groups that list at
    # least one visible child row can draw one: single-node groups have no
    # child rows (and must never show a line over the following row), and a
    # search or scroll that leaves no child visible hides the line too.
    children_get = children.get
    expandable_labels = {label for label in header_has_visible if entry_map.get(label, _DEFAULT_ENTRY)[2] > 1}
    child_labels = {label for kind, label, *_rest in visible_rows if kind == _ROW_CHILD}

    for label in expandable_labels & child_labels:
        if label not in expanded:
            continue

        guide_top = header_slot_bottom.get(label)
        if guide_top is None:
            continue

        color = header_color(label, children, type_node_colors, type_colors, colors)

        line_color = (
            _alpha_mul(color, master_alpha)
            if show_type_colors
            else _alpha_mul(colors["outliner_text"], 0.1 * master_alpha)
        )

        child_count = len(children_get(label, ()))
        guide(
            round(content_x + swatch / 2 - h_scroll),
            guide_top - 1,
            child_count * row_h - 2,
            ui_scale,
            line_color,
        )


def _draw_list_text(
    state: MinimapState,
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    entries,
    meta_by_name: dict,
    geo: dict,
    visible_rows: list,
    entry_map: dict,
    mvp: Any = None,
) -> None:
    """Draw glyph batch, chevrons, row labels, counts, and search UI text."""
    h_scroll = geo.get("h_scroll", 0.0)
    _draw_list_glyph_batch(
        state,
        geo["zone_x"],
        round(geo["view_top"] + state.list.scroll),
        h_scroll,
    )
    _draw_list_chevrons(
        state,
        geo["zone_x"],
        round(geo["view_top"] + state.list.scroll),
        h_scroll,
        _alpha_mul(colors["outliner_text"], 0.8 * master_alpha),
        ui_scale,
    )

    font_id = TYPE_LIST_FONT_ID
    blf.size(font_id, geo["font_size"])

    with_shadow = settings.show_text_shadow and colors["text_shadow_type"] != TEXT_SHADOW_NONE
    if with_shadow:
        apply_text_shadow(font_id, colors, master_alpha, ui_scale)

    label_x = geo["label_x"] - h_scroll
    label_max_width = geo["label_max_width"]
    icon_col_x = geo["icon_col_x"]
    count_right = geo["count_right"]
    row_h = geo["row_h"]
    zone_y = geo["zone_y"]
    zone_h = geo["zone_h"]
    show_counts = geo["show_counts"]
    text_y_off = geo["text_y_off"]

    text_color = geo["text_color"]
    count_color = geo["count_color"]
    selection_color = geo["selection_color"]
    active_color = geo["active_color"]
    match_color = geo["match_color"]
    state_color = geo["dim_color"]

    type_active = geo["type_active"]
    type_selected_counts = geo["type_selected_counts"]
    traits = geo.get("type_node_traits") or {}
    children = geo["children"]

    search_pill_y = geo["search_pill_y"]
    search_pad_v = geo["search_pad_v"]
    search_draw_h = geo["search_draw_h"]
    search_w = geo["search_w"]
    search_text_x = geo["search_text_x"]

    view_top = geo["view_top"]
    view_bottom = geo["view_bottom"]
    zone_scissor = geo["zone_scissor"]
    view_scissor = geo["view_scissor"]

    # Flat rows start their text right after the swatch, no chevron column.
    flat = not bool(getattr(settings, "use_group_by_type", True))
    child_label_x = label_x - icon_col_x if flat else label_x + icon_col_x

    # Row labels are already bounded by the view scissor at the zone edge, so
    # only headers that draw a count next to their title get a narrower clip
    # rect; every other label lets the scissor do the clipping.
    content_left = int(geo["zone_x"])
    pad_right = LIST_PAD_X * ui_scale
    row_clip_right = int(geo["zone_x"] + geo["zone_w"] - pad_right)
    base_label_x = geo["label_x"]

    clip_top = int(zone_y - row_h)
    clip_bottom = int(zone_y + zone_h + row_h)

    header_clip_left = content_left
    header_clip_right = int(base_label_x + label_max_width - pad_right)

    count_clip_right = int(count_right + geo["widest_count"]) if show_counts else 0

    blf.enable(font_id, blf.CLIPPING)

    search_query = state.list.search_query
    case_sensitive = settings.search_case_sensitive
    norm_query = normalize_query(search_query, case_sensitive)

    if search_w > 0:
        search_cursor = min(max(state.list.search_cursor, 0), len(search_query))
        search_text_y = search_pill_y + search_pad_v

        clear_rect = state.list.search_clear_rect
        search_text_right = clear_rect[0] - 2 * ui_scale if clear_rect else count_right

        gpu.state.scissor_set(*zone_scissor)

        # Only the empty placeholder is dimmed: a typed query keeps the normal
        # text color after the field loses focus, so it does not read as disabled.
        search_text_color = (
            _alpha_mul(colors["search_text_selected"], master_alpha)
            if search_query
            else _alpha_mul(colors["search_text"], 0.1 * master_alpha)
        )
        icon_color = _alpha_mul(colors["search_text"], master_alpha)
        icon_size = BUTTON_ICON_SIZE * ui_scale
        icon_margin = (BUTTON_ICON_SIZE + SEARCH_ICON_GAP) * ui_scale
        _draw_search_icon(
            search_text_x,
            search_pill_y + (search_draw_h - icon_size) / 2,
            icon_size,
            icon_color,
            ui_scale,
        )

        base_text_start_x = search_text_x + icon_margin
        search_text_start_x = base_text_start_x
        caret_x = round(base_text_start_x)

        if state.list.search_focused and search_query:
            prefix_w = blf.dimensions(font_id, search_query[:search_cursor])[0]
            caret_unscrolled = base_text_start_x + prefix_w
            if caret_unscrolled > search_text_right:
                # Scroll the text left so the caret stays visible instead of
                # sliding under the clear button. Recomputed every frame, so
                # moving the caret left scrolls back right automatically.
                search_text_start_x = round(base_text_start_x - (caret_unscrolled - search_text_right))
            caret_x = round(min(search_text_start_x + prefix_w, search_text_right))
        state.list.search_text_start_x = search_text_start_x

        if state.list.search_focused:
            _draw_filled_rounded_rect(
                caret_x,
                round(search_pill_y),
                _CARET_WIDTH * ui_scale,
                search_draw_h,
                0.0,
                _alpha_mul(colors["regular_selected"], master_alpha),
                mvp=mvp,
            )

        search_text = search_query if search_query else "Search"

        # The search pill has a solid fill behind its text, so skip the shadow.
        if with_shadow:
            blf.disable(font_id, blf.SHADOW)
        blf.clipping(font_id, int(base_text_start_x), clip_top, int(search_text_right), clip_bottom)
        blf.position(font_id, search_text_start_x, search_text_y, 0)
        blf.color(font_id, *search_text_color)
        blf.draw(font_id, search_text)
        if with_shadow:
            blf.enable(font_id, blf.SHADOW)

        if clear_rect:
            _draw_search_clear_button(
                clear_rect,
                state.list.search_clear_hovered,
                colors,
                master_alpha,
            )

        gpu.state.scissor_set(*view_scissor)

        # The ungrouped list keeps no type entries, so an empty viewport
        # decides there too: rows always fill the view when any exist.
        if not entries and not visible_rows and (search_query or state.list.chips):
            # Sit the message in the first row slot (scroll is always 0 with no
            # rows), aligned with the row label text, so it stays at the top
            # of the list.
            no_match_y = round(view_top - row_h) + text_y_off

            blf.clipping(
                font_id,
                content_left,
                int(view_bottom - row_h),
                int(count_right),
                int(view_top + row_h),
            )

            blf.position(font_id, label_x, no_match_y, 0)
            blf.color(font_id, *count_color)
            blf.draw(font_id, "No results found" if search_query.strip() else "No matching nodes")

    for (
        kind,
        label,
        node_name,
        _slot_bottom,
        _row_idx,
        draw_y,
        child_active,
        child_selected,
    ) in visible_rows:
        text_y = draw_y + text_y_off

        if kind == _ROW_HEADER:
            count_text, count_width, full_count = entry_map.get(label, _DEFAULT_ENTRY)
            selected_count = type_selected_counts.get(label, 0)

            is_active = _header_is_fully_active(label, full_count, selected_count, type_active)
            is_sel = selected_count > 0

            if is_active:
                label_color = active_color
            elif is_sel:
                label_color = selection_color
            else:
                label_color = text_color

            header_text, state_suffix = _type_header_parts(label, full_count, children, meta_by_name, traits)

            # No count means the full zone width; the scissor clips it.
            has_count = show_counts and full_count > 1
            title_clip_right = header_clip_right if has_count else row_clip_right
            blf.clipping(font_id, header_clip_left, clip_top, title_clip_right, clip_bottom)
            _draw_text_with_match(
                font_id,
                label_x,
                text_y,
                header_text,
                label_color,
                match_color,
                norm_query,
                case_sensitive,
            )

            if state_suffix:
                state_x = label_x + blf.dimensions(font_id, header_text)[0]
                blf.position(font_id, state_x, text_y, 0)
                blf.color(font_id, *state_color)
                blf.draw(font_id, state_suffix)

            # Single-node groups already show the node's name in the header
            # text, so their redundant count of 1 is omitted.
            if has_count:
                blf.clipping(font_id, header_clip_right, clip_top, count_clip_right, clip_bottom)
                blf.position(font_id, count_right - count_width, text_y, 0)
                blf.color(font_id, *count_color)
                blf.draw(font_id, count_text)

        else:
            if child_active:
                label_color = active_color
            elif child_selected:
                label_color = selection_color
            else:
                label_color = text_color

            blf.clipping(font_id, content_left, clip_top, row_clip_right, clip_bottom)

            label_text, state_suffix = _child_label_parts(node_name, meta_by_name, label, traits)

            _draw_text_with_match(
                font_id,
                child_label_x,
                text_y,
                label_text,
                label_color,
                match_color,
                norm_query,
                case_sensitive,
            )

            if state_suffix:
                state_x = child_label_x + blf.dimensions(font_id, label_text)[0]
                blf.position(font_id, state_x, text_y, 0)
                blf.color(font_id, *state_color)
                blf.draw(font_id, state_suffix)

    blf.disable(font_id, blf.CLIPPING)

    if with_shadow:
        blf.disable(font_id, blf.SHADOW)

    gpu.state.blend_set("ALPHA")


def _draw_list_scrollbar(
    state: MinimapState,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    geo: dict,
    mvp: Any = None,
) -> None:
    """Draw the vertical list scrollbar thumb when content overflows."""
    state.list.scrollbar.thumb = None
    state.list.scrollbar.track = None

    scroll_max = geo["scroll_max"]
    total_h = geo["total_h"]

    if scroll_max <= 0 or total_h <= 0:
        return

    bar_offset = int(SCROLLBAR_INSET * ui_scale)
    h_reserve = (int(SCROLLBAR_THICKNESS_HOVER) + 2 * bar_offset) if geo.get("h_scroll_max", 0.0) > 0 else 0

    active = state.list.scrollbar.hovered or state.list.scrollbar.dragging
    # Position and draw from the same grow factor, and leave track_x unrounded, so
    # the bar keeps its right edge pinned while it thickens instead of creeping
    # toward the panel border.
    thick = _scrollbar_thickness(ui_scale, _scrollbar_grow(active, state.list.scrollbar.proximity))

    base_y = geo["zone_y"]
    track_x = geo["zone_x"] + geo["zone_w"] - thick - bar_offset
    track_y = base_y + h_reserve
    track_h = max(geo["view_top"] - base_y - h_reserve, 0.0)

    state.list.scrollbar.thumb, state.list.scrollbar.track = _draw_scrollbar(
        track_x,
        track_y,
        track_h,
        track_x,
        base_y + bar_offset + h_reserve,
        max(geo["view_top"] - base_y - 2 * bar_offset - h_reserve, 0.0),
        geo["view_h"] / total_h,
        1.0 - state.list.scroll / scroll_max,
        colors,
        master_alpha,
        ui_scale,
        active,
        mvp=mvp,
        proximity=state.list.scrollbar.proximity,
    )


def _draw_list_h_scrollbar(
    state: MinimapState,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    geo: dict,
    mvp: Any = None,
) -> None:
    """Draw the horizontal list scrollbar thumb when rows overflow sideways."""
    state.list.h_scrollbar.thumb = None
    state.list.h_scrollbar.track = None

    h_scroll_max = geo.get("h_scroll_max", 0.0)
    h_content_w = geo.get("h_content_w", 0.0)
    h_view_w = geo.get("h_view_w", 0.0)

    if h_scroll_max <= 0 or h_content_w <= 0 or h_view_w <= 0:
        return

    bar_offset = int((SCROLLBAR_INSET - 2) * ui_scale)
    v_reserve = int(SCROLLBAR_THICKNESS_HOVER) if geo.get("scroll_max", 0.0) > 0 else 0

    track_x = geo["pill_x"] + bar_offset
    track_right = geo["pill_x"] + geo["pill_w"] - bar_offset - v_reserve
    track_w = max(track_right - track_x, 0.0)
    if track_w <= 0:
        return
    track_y = geo["view_bottom"] + bar_offset

    active = state.list.h_scrollbar.hovered or state.list.h_scrollbar.dragging

    state.list.h_scrollbar.thumb, state.list.h_scrollbar.track = _draw_scrollbar(
        track_x,
        track_y,
        track_w,
        track_x,
        track_y,
        track_w,
        min(max(h_view_w / h_content_w, 0.0), 1.0),
        state.list.h_scroll / h_scroll_max,
        colors,
        master_alpha,
        ui_scale,
        active,
        horizontal=True,
        mvp=mvp,
        proximity=state.list.h_scrollbar.proximity,
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _ensure_type_list_cache(
    state: MinimapState,
    settings,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
) -> None:
    """Rebuild the type-list cache when its key changed.

    The overlay calls this before the corner node-count text so the match
    count published by the cache build lands in the same frame that changed
    it; a filter toggle then never leaves the text stale until the next
    redraw. Hidden lists and missing trees are no-ops, and later calls in the
    same frame are key-matched no-ops.
    """
    if state.list.list_width <= 0:
        return
    tree_data = state.tree_data()
    if not tree_data or not tree_data.get("type_stats"):
        return
    # Follow Active runs before the cache key so a newly expanded type rebuilds its rows this frame.
    _prepare_follow_expansion(state, settings, tree_data)
    key = _type_list_cache_key(state, settings, colors, master_alpha, ui_scale)
    if key != state.cache.list_key or not state.cache.list_layout:
        _build_type_list_cache(state, settings, key, colors, master_alpha, ui_scale)


def _draw_type_list(
    settings,
    state: MinimapState,
    map_x: float,
    map_y: float,
    map_w: float,
    map_h: float,
    padding: float,
    colors: dict,
    master_alpha: float,
    ui_scale: float,
    mvp: Any = None,
) -> None:
    """Draw the interactive node-type list zone on the minimap's left or top edge."""
    state.list.row_rects = []
    state.list.node_rects = []
    state.list.toggle_rects = {}
    state.list.scroll_max = 0.0
    state.list.h_scroll_max = 0.0
    state.list.visible_row_keys = []
    state.list.visible_row_index_map = {}

    if state.list.list_width <= 0:
        _clear_list_interaction(state)
        return

    tree_data = state.tree_data()
    type_stats = tree_data.get("type_stats") if tree_data else None

    if not type_stats:
        _clear_list_interaction(state)
        return

    _ensure_type_list_cache(state, settings, colors, master_alpha, ui_scale)

    entries = state.cache.list_entries or []

    expanded = state.cache.list_effective_expanded or state.list.expanded

    meta_by_name = tree_data.get("type_node_meta") or {}
    layout = state.cache.list_layout or {}

    font_size = layout.get("font_size", int(TYPE_LIST_FONT_SIZE * ui_scale))
    row_h = layout.get("row_h", 16.0)
    line_h = layout.get("line_h", 12.0)
    widest_count = layout.get("widest_count", 0.0)

    state.list.row_height = row_h

    row_gap = 1.0
    row_gap_half = round(row_gap / 2.0)
    row_draw_h = row_h - row_gap

    rows = layout.get("rows")

    # Safety fallback for older/incomplete caches.
    if rows is None:
        if bool(getattr(settings, "use_group_by_type", True)):
            children = state.cache.list_filtered_children or state.cache.list_children or {}
            rows = tuple(_iter_type_list_layout(entries, children, expanded, row_h))
        else:
            tree_data = state.tree_data() or {}
            nodes = flat_type_nodes(
                tree_data.get("type_nodes") or {},
                state.list.search_query,
                search_terms=tree_data.get("type_search_terms"),
                exact_match=settings.search_exact_match,
                case_sensitive=settings.search_case_sensitive,
                labels_only=bool(getattr(settings, "search_labels_only", False)),
            )
            rows = tuple(iter_flat_list_layout(nodes, row_h))
        total_h = len(rows) * row_h
        header_local_bottom = {
            label: local_y - row_h for kind, label, _node_name, local_y in rows if kind == _ROW_HEADER
        }
        entry_map = {lbl: (ct, cw, cnt) for lbl, ct, cw, cnt in entries}
    else:
        total_h = layout.get("total_h", len(rows) * row_h)
        header_local_bottom = layout.get("header_local_bottom") or {}
        entry_map = layout.get("entry_map") or {lbl: (ct, cw, cnt) for lbl, ct, cw, cnt in entries}

    geometry_layout = {
        "font_size": font_size,
        "line_h": line_h,
        "row_h": row_h,
        "widest_count": widest_count,
        "widest_header_count": layout.get("widest_header_count", 0.0),
        "widest_header_plain": layout.get("widest_header_plain", 0.0),
        "widest_child": layout.get("widest_child", 0.0),
        "total_h": total_h,
        "header_local_bottom": header_local_bottom,
        "selected_counts": layout.get("selected_counts"),
    }

    geo = _compute_zone_geometry(
        state,
        settings,
        geometry_layout,
        expanded,
        row_gap,
        row_gap_half,
        row_draw_h,
        map_x,
        map_y,
        map_w,
        map_h,
        padding,
        colors,
        master_alpha,
        ui_scale,
        mvp=mvp,
    )

    # Merge the toolbar hit rects into the shared button rects so hover,
    # arming, and dispatch treat the toolbar like the row buttons, then
    # paint the toolbar with the shared chrome above the map content.
    toolbar_rects = geo["toolbar_rects"]
    if toolbar_rects:
        state.buttons.rects.update(toolbar_rects)
        _paint_toolbar_buttons(toolbar_rects, state, settings, colors, master_alpha, ui_scale, mvp=mvp)

    _draw_filter_chips(state, settings, colors, master_alpha, ui_scale, geo, mvp=mvp)

    # Follow Active reveals the pending node as soon as its row exists, same frame as any expansion.
    if state.list.follow_pending is not None:
        pending = state.list.follow_pending
        pending_children = tree_data.get("type_nodes") if tree_data else None
        row_y = _follow_target_row(rows, pending, _type_label_for_node(pending_children or {}, pending))
        if row_y is not None:
            state.list.scroll = _reveal_scroll(
                state.list.scroll,
                row_y,
                row_h,
                geo["view_top"],
                geo["view_bottom"],
                state.list.scroll_max,
            )
            state.list.follow_pending = None

    saved_scissor = None

    try:
        was_active = gpu.state.scissor_test_get()
        saved_scissor = (was_active, gpu.state.scissor_get() if was_active else None)
    except Exception:
        saved_scissor = None

    try:
        gpu.state.scissor_set(*geo["view_scissor"])
        gpu.state.scissor_test_set(True)
        gpu.state.blend_set("ALPHA")

        view_top = geo["view_top"]
        view_bottom = geo["view_bottom"]
        scroll = state.list.scroll
        row_h = geo["row_h"]

        visible_rows = []
        visible_keys = []
        visible_index = {}
        header_has_visible = set()

        resolve_child = _resolve_child_state

        for row_idx, (kind, label, node_name, local_y) in enumerate(rows):
            slot_top = view_top + scroll + local_y
            slot_bottom = slot_top - row_h

            if slot_top <= view_bottom or slot_bottom >= view_top:
                continue

            draw_y = round(slot_bottom + row_gap_half)

            if kind == _ROW_CHILD:
                child_active, child_selected = resolve_child(
                    meta_by_name,
                    node_name,
                )
            else:
                child_active = False
                child_selected = False

            visible_rows.append(
                (
                    kind,
                    label,
                    node_name,
                    slot_bottom,
                    row_idx,
                    draw_y,
                    child_active,
                    child_selected,
                )
            )

            if kind == _ROW_HEADER:
                row_key = (_ROW_HEADER, label)
            else:
                row_key = (_ROW_CHILD, label, node_name)

            visible_index[row_key] = len(visible_keys)
            visible_keys.append(row_key)
            header_has_visible.add(label)

        state.list.visible_row_keys = visible_keys
        state.list.visible_row_index_map = visible_index

        _draw_list_fills(
            state,
            settings,
            colors,
            master_alpha,
            ui_scale,
            geo,
            visible_rows,
            entry_map,
            header_has_visible,
            mvp=mvp,
        )

        _draw_list_text(
            state,
            settings,
            colors,
            master_alpha,
            ui_scale,
            entries,
            meta_by_name,
            geo,
            visible_rows,
            entry_map,
            mvp=mvp,
        )

    finally:
        try:
            was_active, old_rect = saved_scissor or (False, None)

            if was_active and old_rect:
                gpu.state.scissor_set(*old_rect)
                gpu.state.scissor_test_set(True)
            else:
                gpu.state.scissor_set(0, 0, 65535, 65535)
                gpu.state.scissor_test_set(False)
        except Exception:
            pass

    _draw_list_marquee(state, colors, master_alpha, ui_scale, mvp=mvp)
    _draw_list_scrollbar(state, colors, master_alpha, ui_scale, geo, mvp=mvp)
    _draw_list_h_scrollbar(state, colors, master_alpha, ui_scale, geo, mvp=mvp)
