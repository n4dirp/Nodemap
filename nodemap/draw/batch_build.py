"""Provide GPU batch building for minimap content."""

import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import blf
from gpu_extras.batch import batch_for_shader

from .. import __package__ as base_package
from ..core.constants import (
    BATCH_DRIFT_PX,
    CULL_MARGIN_PX,
    GROUP_MARKER_GAP,
    GROUP_MARKER_THICKNESS,
    MIN_SOCKET_SCALE,
    NODE_ROUNDNESS_DEFAULT,
    SCALE_REBUILD_REL,
    ZOOM_DEFER_RATIO_MAX,
    ZOOM_DEFER_RATIO_MIN,
    ZOOM_SETTLE_MS,
)
from ..core.helpers import _get_node_label_lines
from ..core.list_filter import CHIP_IN_VIEW, bounds_in_view, filter_chip_nodes, filter_matching_nodes, narrow_by_chips
from ..core.state import MinimapState
from ..core.theme import _alpha_mul, _srgb_to_linear
from .gpu_draw import (
    _build_noodle_batch,
    _build_pill_batch,
    _get_batch_poly_shader,
    _get_batch_rect_border_shader,
    _get_batch_rect_shader,
)
from .tree_compile import _resolve_wire_items

logger = logging.getLogger(base_package)


# Upper bound on the shared quad index cache. Every quad count a session passes
# through gets one entry, so a zoom sweep would otherwise grow it without bound;
# over the cap the whole cache is dropped, the same policy the label metrics use.
_QUAD_INDEX_MAX_ENTRIES = 512

_quad_indices: dict[int, list[tuple[int, int, int]]] = {}


def _create_quad_indices(n: int) -> list[tuple[int, int, int]]:
    """Return triangular indices for quad batches, shared per quad count.

    The indices depend on nothing but the count, so every layer of the same size
    reuses one list instead of rebuilding it on each bake. The list is shared,
    never mutated: ``batch_for_shader`` copies the indices into its own GPU
    buffer when the batch is created.
    """
    indices = _quad_indices.get(n)
    if indices is not None:
        return indices
    indices = []
    for i in range(n):
        base = i * 4
        indices.append((base, base + 1, base + 2))
        indices.append((base + 2, base + 3, base))
    if len(_quad_indices) >= _QUAD_INDEX_MAX_ENTRIES:
        _quad_indices.clear()
    _quad_indices[n] = indices
    return indices


def _clear_quad_indices() -> None:
    """Drop the shared quad index cache (unload)."""
    _quad_indices.clear()


# Upper bound on the per-tree label metrics cache. Keys carry the label text,
# font, size, wrap width, and ui scale, so a tree drawn at a fixed zoom reuses
# the same keys on every rebake; the cap bounds a zoom sweep that would
# otherwise grow the cache with every size it passes through.
_LABEL_METRICS_MAX_ENTRIES = 4096

# Wrapped lines, per-line widths, per-line heights, line height, ascent height.
LabelMetrics = tuple[list[str], list[float], list[float], float, float]


def _label_metrics(
    tree_data: dict,
    ctx: "_BakeContext",
    text: str,
    font_size: int,
    max_width: float,
    max_lines: int = 3,
) -> LabelMetrics:
    """Return a label's wrapped lines with their measurements, cached per tree.

    Wrapping and BLF measurement run per node per bake, and a rebake at the same
    zoom measures the same text at the same size, so the results live on the
    shared tree data keyed by everything the measurement depends on. A change of
    ui scale or font size produces a different key rather than a stale hit, and
    the cache is dropped once it grows past the cap.
    """
    cache = tree_data.get("label_metrics")
    if cache is None:
        cache = {}
        tree_data["label_metrics"] = cache
    elif len(cache) > _LABEL_METRICS_MAX_ENTRIES:
        cache.clear()
    key = (text, ctx.font_id, font_size, round(max_width, 2), round(ctx.ui_scale, 3), max_lines)
    metrics = cache.get(key)
    if metrics is not None:
        return metrics
    lines = _get_node_label_lines(text, ctx.font_id, font_size, max_width, max_lines)
    blf.size(ctx.font_id, font_size)
    measured = [blf.dimensions(ctx.font_id, line) for line in lines]
    line_height = blf.dimensions(ctx.font_id, "Ay")[1] + 1
    ascent_height = blf.dimensions(ctx.font_id, "A")[1]
    metrics = (
        lines,
        [width for width, _ in measured],
        [height for _, height in measured],
        line_height,
        ascent_height,
    )
    cache[key] = metrics
    return metrics


def _emit_quad(
    dst: dict,
    left: float,
    top: float,
    right: float,
    bottom: float,
    uv_w: float,
    uv_h: float,
    radius: float,
    color,
    half_size: tuple[float, float] | None = None,
    line_width: float | None = None,
) -> None:
    """Append one rounded-rect quad to a layer's scratch attributes.

    Sockets and reroutes pass a smaller ``half_size`` than their panned uv
    span; everything else derives it from the uv span.
    """
    dst["pos"].extend([(left, top, 0.0), (right, top, 0.0), (right, bottom, 0.0), (left, bottom, 0.0)])
    dst["uv"].extend([(-uv_w, -uv_h), (uv_w, -uv_h), (uv_w, uv_h), (-uv_w, uv_h)])
    hs = half_size if half_size is not None else (uv_w, uv_h)
    dst["half_size"].extend([hs] * 4)
    dst["radius"].extend([radius] * 4)
    dst["color"].extend([color] * 4)
    line_widths = dst.get("line_width")
    if line_widths is not None:
        line_widths.extend([line_width] * 4)


def _compute_frame_depths(node_infos: list[dict]) -> dict[int, int]:
    """Return ``{frame ptr: nesting depth}`` for every frame node."""
    frames = [
        (
            info["ptr"],
            info["tree_x"],
            info["tree_y"],
            info["tree_w"],
            info["tree_h"],
        )
        for info in node_infos
        if info["is_frame"]
    ]
    depths: dict[int, int] = {}
    for ptr, x0, y0, w0, h0 in frames:
        depth = 0
        for cptr, cx0, cy0, cw0, ch0 in frames:
            if cptr == ptr or (cw0, ch0) == (w0, h0):
                continue
            if cx0 <= x0 and cy0 <= y0 and cx0 + cw0 >= x0 + w0 and cy0 + ch0 >= y0 + h0:
                depth += 1
        depths[ptr] = depth
    return depths


def _resolve_frame_label_layout(entries: list[dict], ui_scale: float) -> list[dict]:
    """Return frame labels with collisions resolved and unplaceable labels dropped."""
    if not entries:
        return []
    gap = 1.0 * ui_scale
    half_gap = gap * 0.5
    placed: list[tuple[float, float, float, float]] = []
    resolved: list[dict] = []
    # A label never needs more passes than the number of distinct blocker
    # bottoms it can collide with; the cap guards against degenerate layouts
    # (near-coincident frame edges) where sub-pixel shifts would otherwise
    # keep the loop alive for millions of iterations and hang the draw handler.
    max_passes = max(1, len(entries) * 2)
    for entry in sorted(entries, key=lambda e: (e["depth"], -e["rect"][1])):
        x, y, w, h = entry["rect"]
        budget = entry["frame_h"] * 0.5
        total_shift = 0.0
        dropped = False
        passes = 0
        while passes < max_passes:
            passes += 1
            lowest_bottom = None
            for px, py, pw, ph in placed:
                if x + w + half_gap <= px - half_gap:
                    continue
                if px + pw + half_gap <= x - half_gap:
                    continue
                if y + h + half_gap <= py - half_gap:
                    continue
                if py + ph + half_gap <= y - half_gap:
                    continue
                if lowest_bottom is None or py < lowest_bottom:
                    lowest_bottom = py
            if lowest_bottom is None:
                break
            new_y = lowest_bottom - h - gap
            shift = y - new_y
            # Drop when a pass makes no real progress: the label would sit
            # exactly at a blocker bottom it can no longer clear.
            if shift <= 1e-6:
                dropped = True
                break
            if total_shift + shift > budget:
                dropped = True
                break
            y = new_y
            total_shift += shift
        if passes >= max_passes:
            dropped = True
        if dropped:
            continue
        entry["rect"] = (x, y, w, h)
        placed.append(entry["rect"])
        resolved.append(entry)
    return resolved


@dataclass
class _BakeContext:
    """Bake-time shared parameters and per-layer scratch attribute buffers."""

    state: MinimapState
    tree_data: dict
    node_infos: list
    frame_depths: dict
    scale: float
    bake_scale: float
    origin_x: float
    origin_y: float
    ui_scale: float
    font_id: int
    min_dim: float
    cull_left: float
    cull_right: float
    cull_bottom: float
    cull_top: float
    show_borders: bool
    node_backdrop: tuple
    frame_backdrop: tuple
    filter_names: frozenset[str] | None
    frame_label_entries: list
    node_labels: list
    fill_attr: dict
    frame_fill_attr: dict
    border_attr: dict
    frame_border_attr: dict


def _emit_node(ctx: "_BakeContext", info: dict) -> None:
    """Emit one node's fill/border quads plus its label scratch entries."""
    node_w_raw = info["tree_w"] * ctx.bake_scale
    node_h_raw = info["tree_h"] * ctx.bake_scale
    bx = (info["tree_x"] - ctx.origin_x) * ctx.bake_scale
    by = (info["tree_y"] - ctx.origin_y) * ctx.bake_scale
    node_w = max(node_w_raw, 1.0)
    node_h = max(node_h_raw, 1.0)
    is_frame = info["is_frame"]

    # Cull nodes whose quads cannot intersect the minimap interior
    if bx >= ctx.cull_right or bx + node_w <= ctx.cull_left or by >= ctx.cull_top or by + node_h <= ctx.cull_bottom:
        return

    # Under an active search, non-matching nodes keep only their
    # solid fill — borders, labels, highlights, sockets, and wires are
    # hidden so the map mirrors the filtered list.
    is_filtered_out = ctx.filter_names is not None and info.get("name") not in ctx.filter_names
    fill_color = info["fill_color"]
    if is_filtered_out:
        # Non-matching nodes fall back to the default backdrop colors
        # (node_backdrop for nodes, frame_node for frames) instead of their
        # per-type color, keeping the dimmed alpha.
        backdrop = ctx.frame_backdrop if is_frame else ctx.node_backdrop
        fill_color = _alpha_mul(backdrop, 0.6)

    if is_frame:
        node_r = info["node_r_base"] * ctx.ui_scale * 1.6
    else:
        node_r = info["node_r_base"] * ctx.ui_scale * (ctx.bake_scale * 2)

    is_tiny = (node_w < ctx.min_dim or node_h < ctx.min_dim) and not is_frame

    border_color = info["border_color"]
    border_w = info["border_w"]

    # Borders always emit vertices regardless of on-screen size so they
    # stay visible at any zoom (hover and normal alike); the SDF shader
    # clamps the line width for tiny nodes.
    draw_border = ctx.show_borders

    if is_tiny:
        node_w_final = max(node_w, ctx.min_dim)
        node_h_final = max(node_h, ctx.min_dim)
        half_w = node_w_final / 2
        half_h = node_h_final / 2
        right = bx + node_w_final
        bottom = by + node_h_final
        _emit_quad(ctx.fill_attr, bx, by, right, bottom, half_w, half_h, node_r, fill_color)
        if draw_border and not is_filtered_out:
            _emit_quad(
                ctx.border_attr, bx, by, right, bottom, half_w, half_h, node_r, border_color, line_width=border_w
            )
    else:
        half_w = node_w / 2
        half_h = node_h / 2
        right = bx + node_w
        bottom = by + node_h
        _emit_quad(
            ctx.frame_fill_attr if is_frame else ctx.fill_attr,
            bx,
            by,
            right,
            bottom,
            half_w,
            half_h,
            node_r,
            fill_color,
        )
        if draw_border and not is_filtered_out:
            _emit_quad(
                ctx.frame_border_attr if is_frame else ctx.border_attr,
                bx,
                by,
                right,
                bottom,
                half_w,
                half_h,
                node_r,
                border_color,
                line_width=border_w,
            )

        if not is_filtered_out and is_frame:
            # Zoom gate evaluated live per bake (user_zoom drives scale),
            # so labels appear/disappear at the threshold without waiting
            # for a tree recompile.
            if not ctx.state.view.user_zoom >= 0.8:
                return
            frame_label = info.get("frame_label")
            if frame_label:
                text, text_color, bg_label_color = frame_label
                label_font_size = max(6, min(11, int(11 * ctx.ui_scale * ctx.bake_scale * 8)))
                blf.size(ctx.font_id, label_font_size)
                text_w, text_h = blf.dimensions(ctx.font_id, text)
                label_pad = 2 * ctx.ui_scale
                label_w = text_w + 2 * label_pad
                label_h = text_h + 2 * label_pad
                ctx.frame_label_entries.append(
                    {
                        "text": text,
                        "text_color": text_color,
                        "bg_label_color": bg_label_color,
                        "font_size": label_font_size,
                        "text_w": text_w,
                        "text_h": text_h,
                        "pad": label_pad,
                        "node_r": node_r,
                        "frame_h": node_h,
                        "depth": ctx.frame_depths.get(info["ptr"], 0),
                        "rect": (
                            bx + (node_w - label_w) / 2,
                            by + node_h + 3 * ctx.ui_scale - label_pad,
                            label_w,
                            label_h,
                        ),
                    }
                )
        elif not is_filtered_out and not is_frame:
            label_type = info.get("node_label_type")
            label_text = info.get("node_label_text")
            if label_type and label_text and node_w > 6 * ctx.ui_scale and node_h > 6 * ctx.ui_scale:
                text_color = info["node_label_color"]
                if label_type == "full":
                    font_size = max(6, min(int(11 * ctx.ui_scale), int(min(node_w, node_h) * 0.35)))
                    lines, line_widths, _, line_h, ascent_h = _label_metrics(
                        ctx.tree_data, ctx, label_text, font_size, node_w - 4 * ctx.ui_scale
                    )
                    if lines:
                        text_block_h = (len(lines) - 1) * line_h + ascent_h
                        start_y = by + (node_h - text_block_h) / 2
                        for i, line in enumerate(lines):
                            label_x = bx + (node_w - line_widths[i]) / 2
                            label_y = start_y + (len(lines) - 1 - i) * line_h
                            ctx.node_labels.append((ctx.font_id, line, label_x, label_y, text_color, font_size))
                else:
                    font_size = max(6, min(int(11 * ctx.ui_scale), int(min(node_w, node_h) * 0.45)))
                    # An infinite wrap width keeps the label on one line, so the
                    # first width and height are the measured text extent.
                    _, line_widths, line_heights, _, _ = _label_metrics(
                        ctx.tree_data, ctx, label_text, font_size, math.inf
                    )
                    # A wide compact label can outgrow a narrow node, so shrink
                    # the font once until the text fits the node width.
                    available_width = node_w - 2 * ctx.ui_scale
                    if line_widths[0] > available_width:
                        font_size = max(6, int(font_size * available_width / line_widths[0]))
                        _, line_widths, line_heights, _, _ = _label_metrics(
                            ctx.tree_data, ctx, label_text, font_size, math.inf
                        )
                    text_x = bx + (node_w - line_widths[0]) / 2
                    text_y = by + (node_h - line_heights[0]) / 2
                    ctx.node_labels.append((ctx.font_id, label_text, text_x, text_y, text_color, font_size))


def _emit_frame_labels(ctx: "_BakeContext") -> None:
    """Resolve frame-label collisions and emit their backdrops plus text."""
    for entry in _resolve_frame_label_layout(ctx.frame_label_entries, ctx.ui_scale):
        rect_x, rect_y, _, _ = entry["rect"]
        label_pad = entry["pad"]

        ctx.node_labels.append(
            (
                ctx.font_id,
                entry["text"],
                rect_x + label_pad,
                rect_y + label_pad,
                entry["text_color"],
                entry["font_size"],
            )
        )


def _bake_rect(ctx: "_BakeContext", src: dict, get_shader, cache_field: str, has_line_width: bool) -> None:
    """Bake one rounded-rect layer's scratch attributes into a GPU batch."""
    cache = ctx.state.cache
    num = len(src["pos"]) // 4
    if num <= 0:
        setattr(cache, cache_field, None)
        return
    data = {
        "pos": src["pos"],
        "uv": src["uv"],
        "halfSize": src["half_size"],
        "radius": src["radius"],
        "color": src["color"],
    }
    if has_line_width:
        data["lineWidth"] = src["line_width"]
    setattr(cache, cache_field, batch_for_shader(get_shader(), "TRIS", data, indices=_create_quad_indices(num)))


def _bake_sockets(ctx: "_BakeContext") -> None:
    """Bake socket-ph, reroute label entries, and the socket pill batch."""
    pill_h = max(1, ctx.tree_data["socket_ph_base"] * ctx.bake_scale * ctx.ui_scale)
    pill_w = pill_h
    # Extend node labels with reroute labels before socket batch cull check,
    # keeping a single BLF measurement pass for all text.
    reroute_labels_raw = ctx.tree_data.get("reroute_labels_raw") if ctx.tree_data.get("reroute_on") else None
    if reroute_labels_raw and ctx.scale >= MIN_SOCKET_SCALE:
        # Quick visibility cull for labels: skip far off-screen reroutes
        # to avoid BLF measurement overhead.
        for entry in reroute_labels_raw:
            tree_x = entry.get("tree_x")
            tree_y = entry.get("tree_y")
            if tree_x is None or tree_y is None:
                continue
            if ctx.filter_names is not None and entry.get("node_name") not in ctx.filter_names:
                continue
            baked_x = (tree_x - ctx.origin_x) * ctx.bake_scale
            baked_y = (tree_y - ctx.origin_y) * ctx.bake_scale
            if (
                baked_x < ctx.cull_left - 60
                or baked_x > ctx.cull_right + 60
                or baked_y < ctx.cull_bottom - 20
                or baked_y > ctx.cull_top + 40
            ):
                continue
            text = entry.get("text", "")
            if not text:
                continue
            text_color = entry.get("color") or _alpha_mul((1.0, 1.0, 1.0, 1.0), 1.0)
            font_size = max(6, min(11, int(10 * ctx.ui_scale)))
            blf.size(ctx.font_id, font_size)
            text_w, text_h = blf.dimensions(ctx.font_id, text)
            label_x = baked_x - text_w * 0.5
            label_y = baked_y + pill_h * 0.5 + 3.0 * ctx.ui_scale
            ctx.state.cache.node_labels.append((ctx.font_id, text, label_x, label_y, text_color, font_size))

    socket_items_by_node = ctx.tree_data.get("socket_items_by_node") or {}
    if socket_items_by_node and ctx.scale >= MIN_SOCKET_SCALE:
        half_w = pill_w / 2
        half_h = pill_h / 2
        pill_radius = pill_h / 2
        socket_pos = []
        socket_uv = []
        socket_half_size = []
        socket_radius = []
        socket_color = []
        socket_attr = {
            "pos": socket_pos,
            "uv": socket_uv,
            "half_size": socket_half_size,
            "radius": socket_radius,
            "color": socket_color,
        }
        socket_pad = 1.5
        if ctx.filter_names is not None:
            name_by_ptr = {info.get("ptr"): info.get("name") for info in ctx.node_infos}
        for node_ptr, dots in socket_items_by_node.items():
            if ctx.filter_names is not None and name_by_ptr.get(node_ptr) not in ctx.filter_names:
                continue
            for color, sx_tree, sy_tree in dots:
                socket_baked_x = (sx_tree - ctx.origin_x) * ctx.bake_scale
                socket_baked_y = (sy_tree - ctx.origin_y) * ctx.bake_scale
                # Cull far off-screen sockets before emitting vertices, like
                # the reroute pills.
                if (
                    socket_baked_x < ctx.cull_left - half_w - socket_pad - 2
                    or socket_baked_x > ctx.cull_right + half_w + socket_pad + 2
                    or socket_baked_y < ctx.cull_bottom - half_h - socket_pad - 2
                    or socket_baked_y > ctx.cull_top + half_h + socket_pad + 2
                ):
                    continue
                linear_color = _srgb_to_linear(color)
                _emit_quad(
                    socket_attr,
                    socket_baked_x - half_w - socket_pad,
                    socket_baked_y - half_h - socket_pad,
                    socket_baked_x + half_w + socket_pad,
                    socket_baked_y + half_h + socket_pad,
                    half_w + socket_pad,
                    half_h + socket_pad,
                    pill_radius,
                    linear_color,
                    half_size=(half_w, half_h),
                )
        num_sockets = len(socket_pos) // 4
        if num_sockets > 0:
            shader = _get_batch_rect_shader()
            ctx.state.cache.socket_batch = batch_for_shader(
                shader,
                "TRIS",
                {
                    "pos": socket_pos,
                    "uv": socket_uv,
                    "halfSize": socket_half_size,
                    "radius": socket_radius,
                    "color": socket_color,
                },
                indices=_create_quad_indices(num_sockets),
            )
        else:
            ctx.state.cache.socket_batch = None
    else:
        ctx.state.cache.socket_batch = None


def _bake_reroutes(ctx: "_BakeContext") -> None:
    """Bake the reroute pill batch, scale-gated like sockets."""
    pill_h = max(1, ctx.tree_data["socket_ph_base"] * ctx.bake_scale * ctx.ui_scale)
    pill_w = pill_h
    reroute_items = ctx.tree_data.get("reroute_items") if ctx.tree_data.get("reroute_on") else None
    if reroute_items and ctx.scale >= MIN_SOCKET_SCALE:
        half_w = pill_w / 2
        half_h = pill_h / 2
        pill_radius = pill_h / 2
        reroute_pos: list[tuple[float, float, float]] = []
        reroute_uv: list[tuple[float, float]] = []
        reroute_half_size: list[tuple[float, float]] = []
        reroute_radius: list[float] = []
        reroute_color_list: list[tuple[float, float, float, float]] = []
        reroute_attr = {
            "pos": reroute_pos,
            "uv": reroute_uv,
            "half_size": reroute_half_size,
            "radius": reroute_radius,
            "color": reroute_color_list,
        }
        pad = 1.5
        reroute_by_name = ctx.tree_data.get("reroute_by_name") or {}
        # Reroutes join the list as the "Reroute" group, so filter_names
        # already covers them. Non-matching reroutes keep a dimmed pill,
        # like any other non-matching node, instead of disappearing.
        dimmed_pill = _alpha_mul(ctx.node_backdrop, 0.6)
        for name, (pill_color, rx_tree, ry_tree) in reroute_by_name.items():
            is_filtered_out = ctx.filter_names is not None and name not in ctx.filter_names
            baked_x = (rx_tree - ctx.origin_x) * ctx.bake_scale
            baked_y = (ry_tree - ctx.origin_y) * ctx.bake_scale
            # Cull far off-screen reroutes before emitting vertices.
            if (
                baked_x < ctx.cull_left - half_w - 2
                or baked_x > ctx.cull_right + half_w + 2
                or baked_y < ctx.cull_bottom - half_h - 2
                or baked_y > ctx.cull_top + half_h + 2
            ):
                continue
            # Dimmed pills use the same neutral, reduced-alpha fill as
            # non-matching nodes so both read the same way.
            linear_color = dimmed_pill if is_filtered_out else _srgb_to_linear(pill_color)
            _emit_quad(
                reroute_attr,
                baked_x - half_w - pad,
                baked_y - half_h - pad,
                baked_x + half_w + pad,
                baked_y + half_h + pad,
                half_w + pad,
                half_h + pad,
                pill_radius,
                linear_color,
                half_size=(half_w, half_h),
            )
        num_reroutes = len(reroute_pos) // 4
        if num_reroutes > 0:
            shader = _get_batch_rect_shader()
            ctx.state.cache.reroute_batch = batch_for_shader(
                shader,
                "TRIS",
                {
                    "pos": reroute_pos,
                    "uv": reroute_uv,
                    "halfSize": reroute_half_size,
                    "radius": reroute_radius,
                    "color": reroute_color_list,
                },
                indices=_create_quad_indices(num_reroutes),
            )
        else:
            ctx.state.cache.reroute_batch = None
    else:
        ctx.state.cache.reroute_batch = None


def _bake_zone_fills(ctx: "_BakeContext", show_zone_fills: bool, master_alpha: float) -> None:
    """Bake the zone-body fill polygons (filleted convex hulls) as one batch.

    Triangulates each hull as a fan from its first vertex, so no center-line
    seams appear with the translucent fill.
    """
    cache = ctx.state.cache
    zone_fills = ctx.tree_data.get("zone_fills") if show_zone_fills else None
    if not zone_fills:
        cache.zone_fills_batch = None
        return
    pos: list[tuple[float, float, float]] = []
    color_list: list[tuple[float, float, float, float]] = []
    indices: list[tuple[int, int, int]] = []
    for entry in zone_fills:
        hull = entry.get("hull")
        if not hull or len(hull) < 3:
            continue
        color = _alpha_mul(entry["color"], master_alpha)
        baked = [((x - ctx.origin_x) * ctx.bake_scale, (y - ctx.origin_y) * ctx.bake_scale) for x, y in hull]
        min_x = min(p[0] for p in baked)
        max_x = max(p[0] for p in baked)
        min_y = min(p[1] for p in baked)
        max_y = max(p[1] for p in baked)
        if max_x < ctx.cull_left or min_x > ctx.cull_right or max_y < ctx.cull_bottom or min_y > ctx.cull_top:
            continue
        base = len(pos)
        pos.extend((px, py, 0.0) for px, py in baked)
        color_list.extend([color] * len(baked))
        for i in range(1, len(baked) - 1):
            indices.append((base, base + i, base + i + 1))
    if pos:
        cache.zone_fills_batch = batch_for_shader(
            _get_batch_poly_shader(),
            "TRIS",
            {"pos": pos, "color": color_list},
            indices=indices,
        )
    else:
        cache.zone_fills_batch = None


def build_hover_highlight_batch(
    state: MinimapState,
    ui_scale: float,
    master_alpha: float,
    highlight_border: tuple | None,
) -> Any:
    """Build the list-hover outline batch, or None when nothing is hovered.

    Emits one outside rounded-rect outline per hovered node — a node hover
    covers a single node, a type hover every node of that type — in bake
    space with the same geometry the baked highlight used to use. Rebuilt
    per frame by the highlight layer so hover changes never invalidate the
    baked content batches. Outlines follow the type list's own narrowing, so a
    group hover lights up only the nodes the list shows.
    """
    if highlight_border is None:
        return None
    tree_data = state.tree_data()
    if not tree_data:
        return None
    origin = tree_data.get("origin")
    if not origin:
        return None
    bake_scale = state.cache.batch_scale
    if bake_scale <= 0.0:
        return None
    hovered_type = state.list.hovered_type_label
    hovered_node_name = state.interaction.hovered_node_id
    if hovered_type is None and hovered_node_name is None:
        return None
    filter_names = state.cache.filter_names
    # In View narrows the list only — it never hides or dims minimap content —
    # so it is absent from the recorded filter_names and has to be applied here,
    # against the live viewport rect, to keep the highlight on the listed nodes.
    in_view_rect = state.list.view_rect if CHIP_IN_VIEW in state.list.chips else None

    origin_x, origin_y = origin
    highlight_outline = _srgb_to_linear(_alpha_mul(highlight_border, 0.8 * master_alpha))
    highlight_margin = 2.0 * ui_scale
    min_dim = 3.0 * ui_scale
    pos: list = []
    uv: list = []
    half_size: list = []
    radius: list = []
    color: list = []
    line_width: list = []
    attr = {
        "pos": pos,
        "uv": uv,
        "half_size": half_size,
        "radius": radius,
        "color": color,
        "line_width": line_width,
    }

    for info in tree_data["node_infos"]:
        name = info.get("name")
        if hovered_node_name is not None and name == hovered_node_name:
            pass  # node hover matches by name
        elif hovered_type is not None and info.get("type_label") == hovered_type:
            pass  # type hover matches every node of the type
        else:
            continue
        if filter_names is not None and name not in filter_names:
            continue
        if in_view_rect is not None and not bounds_in_view(
            (info["tree_x"], info["tree_y"], info["tree_w"], info["tree_h"]), in_view_rect
        ):
            continue
        is_frame = info["is_frame"]
        node_w = max(info["tree_w"] * bake_scale, 1.0)
        node_h = max(info["tree_h"] * bake_scale, 1.0)
        bx = (info["tree_x"] - origin_x) * bake_scale
        by = (info["tree_y"] - origin_y) * bake_scale
        if is_frame:
            node_r = info["node_r_base"] * ui_scale * 1.6
        else:
            node_r = info["node_r_base"] * ui_scale * (bake_scale * 2)
            if node_w < min_dim or node_h < min_dim:
                node_w = max(node_w, min_dim)
                node_h = max(node_h, min_dim)
        outline_w = node_w + highlight_margin * 2
        outline_h = node_h + highlight_margin * 2
        _emit_quad(
            attr,
            bx - highlight_margin,
            by - highlight_margin,
            bx - highlight_margin + outline_w,
            by - highlight_margin + outline_h,
            outline_w / 2,
            outline_h / 2,
            node_r,
            highlight_outline,
            line_width=highlight_margin,
        )

    num = len(pos) // 4
    if num <= 0:
        return None
    return batch_for_shader(
        _get_batch_rect_border_shader(),
        "TRIS",
        {
            "pos": pos,
            "uv": uv,
            "halfSize": half_size,
            "radius": radius,
            "color": color,
            "lineWidth": line_width,
        },
        indices=_create_quad_indices(num),
    )


# A panel drag, a list animation step, and float recombination all shift the
# window bounds by fractions of a pixel, so the staleness test compares them with
# a tolerance rather than exact equality.
_CULL_TOLERANCE_PX = 0.25


def _cull_matches(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    """Return True when two cull signatures describe the same window extent."""
    return all(abs(left - right) <= _CULL_TOLERANCE_PX for left, right in zip(first, second, strict=True))


def _ensure_minimap_batches(
    minimap_state: MinimapState,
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
    node_backdrop,
    frame_backdrop,
    show_borders,
    list_visible=False,
    wire_curvature: int = 5,
    wire_thickness: float = 1.0,
    node_outline: tuple | None = None,
    show_zone_fills: bool = True,
    search_exact_match: bool = False,
    search_case_sensitive: bool = False,
    search_labels_only: bool = False,
) -> None:
    """Bake content batches in map-local space, rebuilding only when stale."""
    shared = minimap_state.shared
    if shared is None:
        return
    tree_data = shared.tree_data
    if tree_data is None:
        return
    origin = tree_data.get("origin")
    if not origin:
        return

    query = minimap_state.list.search_query.strip()
    chips = frozenset(minimap_state.list.chips) if list_visible else frozenset()
    tree_id = shared.tree_ptr
    key = (
        tree_id,
        shared.position_version,
        round(ui_scale, 3),
        show_borders,
        bool(show_zone_fills),
        bool((query or chips) and list_visible),
        query,
        chips,
        search_exact_match,
        search_case_sensitive,
        search_labels_only,
    )
    bake_scale = minimap_state.cache.batch_scale
    anchor_x, anchor_y = minimap_state.cache.batch_anchor
    # The cull window and the baked typography assume the panel the bake was
    # culled against, so a different one is a rebuild reason in its own right —
    # but only in its extent, never in its screen position. Batches live in
    # origin-local space and the content matrix places them at the anchor, so a
    # panel drag translates the window with the panel and leaves every baked
    # vertex correct: the panel offset cancels out of the window bounds, since
    # the anchor is derived from the panel rect. Adding the pan back cancels the
    # view offset too, which the drift trigger below already budgets for. What is
    # left — the panel size and the insets the content rect reserves (type list,
    # button row) — is the only part a rebuild can depend on, and it never counts
    # as a zoom defer.
    cull = (
        map_x - map_anchor_x + minimap_state.view.pan[0],
        map_y - map_anchor_y + minimap_state.view.pan[1],
        map_w,
        map_h,
    )
    previous_cull = minimap_state.cache.batch_cull
    cull_changed = not _cull_matches(cull, previous_cull)
    # True while the new window sits inside the margin the last bake was culled
    # with: every node, wire, and label the new window can show is already in
    # the baked geometry, so a resize can keep that bake for one more frame.
    # An uninitialised previous window (zero width) is never deferred.
    cull_defer_safe = (
        previous_cull[2] > 0.0
        and cull[0] >= previous_cull[0] - CULL_MARGIN_PX
        and cull[1] >= previous_cull[1] - CULL_MARGIN_PX
        and cull[0] + cull[2] <= previous_cull[0] + previous_cull[2] + CULL_MARGIN_PX
        and cull[1] + cull[3] <= previous_cull[1] + previous_cull[3] + CULL_MARGIN_PX
    )
    # A settle bump changes only the compile generations, so wire freshness
    # must gate the early return too — otherwise wires stay frozen at their
    # pre-drag positions until an unrelated rebuild trigger fires. The regular
    # wires ride geometry_version alone (positions, link endpoints, structure);
    # markers and wire highlights ride both generations, since selection and
    # color changes repaint them without moving any wire.
    # Both keys carry the bake origin: every batch is stored in origin-local
    # space, and a compile that moves the tree bounds (a node drag settles
    # first, then any style edit recompiles) shifts the origin without moving a
    # single endpoint. Skipping those generations would leave them baked around
    # the old origin, displacing every wire against the node rects.
    origin_key = (round(origin[0], 3), round(origin[1], 3))
    wire_key = (
        tree_id,
        shared.geometry_version,
        origin_key,
        round(ui_scale, 3),
        int(wire_curvature),
        round(wire_thickness, 3),
        query,
        chips,
        search_exact_match,
        search_case_sensitive,
        search_labels_only,
    )
    style_key = (
        tree_id,
        shared.geometry_version,
        shared.style_version,
        origin_key,
        round(ui_scale, 3),
        show_borders,
        int(wire_curvature),
        round(wire_thickness, 3),
        query,
        chips,
        search_exact_match,
        search_case_sensitive,
        search_labels_only,
    )
    wire_fresh = wire_key == minimap_state.cache.wire_key and minimap_state.cache.wire_scale == bake_scale
    style_fresh = style_key == minimap_state.cache.style_key and minimap_state.cache.style_scale == bake_scale
    # Wire batches are culled against the view window, so their staleness is
    # measured from the last tessellation anchor — batch_anchor updates on
    # every rebuild and would mask drift that accumulated across them. An
    # unculled bake (whole tree inside the window) holds every wire, so drift
    # cannot expose a missing one and the trigger stays quiet.
    wire_drift = max(
        abs(map_anchor_x - minimap_state.cache.wire_anchor[0]),
        abs(map_anchor_y - minimap_state.cache.wire_anchor[1]),
    )
    wire_drift_stale = wire_drift > BATCH_DRIFT_PX and not minimap_state.cache.wire_unculled
    # Milliseconds, so the settle window below lines up with ZOOM_SETTLE_MS.
    now = time.monotonic() * 1000.0
    # Track active zoom so scale-bucket rebuilds can be deferred until the
    # zoom gesture settles (see the defer branch below).
    if abs(scale - minimap_state.cache.last_seen_scale) > 1e-4 * max(abs(scale), 1e-6):
        minimap_state.cache.scale_last_change_ts = now
    minimap_state.cache.last_seen_scale = scale
    if (
        key == minimap_state.cache.batch_key
        and wire_fresh
        and style_fresh
        and not cull_changed
        and not wire_drift_stale
        and bake_scale > 0.0
        and abs(scale - bake_scale) <= SCALE_REBUILD_REL * max(bake_scale, 1e-6)
        and abs(map_anchor_x - anchor_x) <= BATCH_DRIFT_PX
        and abs(map_anchor_y - anchor_y) <= BATCH_DRIFT_PX
    ):
        return
    # While the scale is still changing, keep the current bake and let the
    # content matrix scale it exactly. Rebuild once the zoom settles or the
    # drift escapes the ratio window (culling/typography would go stale). A
    # panel resize is never deferred: its larger bake would keep stale culling
    # and label sizes, and the ratio window only ever matches reductions.
    if (
        key == minimap_state.cache.batch_key
        and wire_fresh
        and style_fresh
        and not cull_changed
        and not wire_drift_stale
        and bake_scale > 0.0
        and abs(map_anchor_x - anchor_x) <= BATCH_DRIFT_PX
        and abs(map_anchor_y - anchor_y) <= BATCH_DRIFT_PX
        and abs(scale - bake_scale) > SCALE_REBUILD_REL * max(bake_scale, 1e-6)
        and (now - minimap_state.cache.scale_last_change_ts) < ZOOM_SETTLE_MS
        and ZOOM_DEFER_RATIO_MIN * bake_scale <= scale <= ZOOM_DEFER_RATIO_MAX * bake_scale
    ):
        return
    # A panel or list resize moves the cull window, which on its own forces a
    # rebuild. While the new window stays inside the last bake's cull margin the
    # geometry still covers it, so the gesture reuses the bake and only the
    # frames that leave the margin — or the release, which clears batch_cull —
    # pay for a rebuild. The scale must stay inside the sticky window: a resize
    # that reframes also changes label sizes and culling density.
    if (
        key == minimap_state.cache.batch_key
        and wire_fresh
        and style_fresh
        and not wire_drift_stale
        and bake_scale > 0.0
        and cull_changed
        and cull_defer_safe
        and abs(scale - bake_scale) <= SCALE_REBUILD_REL * max(bake_scale, 1e-6)
        and abs(map_anchor_x - anchor_x) <= BATCH_DRIFT_PX
        and abs(map_anchor_y - anchor_y) <= BATCH_DRIFT_PX
    ):
        return

    # Short tags ride alongside the readable reasons so the tally counts one
    # class of trigger per rebuild, whatever else fired in the same frame.
    reason_tags: list[str] = []
    reasons = []
    if key != minimap_state.cache.batch_key:
        reason_tags.append("key")
        reasons.append("batch_key mismatch")
    if not wire_fresh:
        reasons.append("wires stale")
    if not style_fresh:
        reasons.append("markers/highlights stale")
    if cull_changed:
        reason_tags.append("cull")
        reasons.append("cull window changed")
    if bake_scale <= 0.0 or abs(scale - bake_scale) > SCALE_REBUILD_REL * max(bake_scale, 1e-6):
        reason_tags.append("scale")
        reasons.append(f"scale {bake_scale:.4f} -> {scale:.4f}")
    if abs(map_anchor_x - anchor_x) > BATCH_DRIFT_PX or abs(map_anchor_y - anchor_y) > BATCH_DRIFT_PX:
        reason_tags.append("drift")
        reasons.append(f"drift ({map_anchor_x - anchor_x:.1f}, {map_anchor_y - anchor_y:.1f}) px")
    if wire_drift_stale:
        reason_tags.append("wire_drift")
        reasons.append(f"wire drift ({wire_drift:.1f} px)")
    if not reason_tags:
        reason_tags.append("initial")
    stats = minimap_state.cache.rebuild_stats
    stats.record("content", *reason_tags)
    # Covers the whole bake body, wire and marker stages included; those two are
    # timed separately below so their share stays readable.
    rebuild_start = time.perf_counter()
    logger.debug("BATCH_BUILD triggered: %s", ", ".join(reasons) if reasons else "initial")

    origin_x, origin_y = origin
    # Sticky bake scale: adopt the live scale only when the drift budget is
    # exceeded, so fill and wire generations always share one bake scale
    # (and thus one content-matrix factor) between bucket crossings.
    prev_bake_scale = minimap_state.cache.batch_scale
    if prev_bake_scale > 0.0 and abs(scale - prev_bake_scale) <= SCALE_REBUILD_REL * max(prev_bake_scale, 1e-6):
        bake_scale = prev_bake_scale
    else:
        bake_scale = scale

    font_id = 0
    min_dim = 3.0 * ui_scale
    node_infos = tree_data["node_infos"]
    frame_depths = tree_data.get("frame_depths") or _compute_frame_depths(node_infos)
    frame_label_entries: list[dict] = []
    # Active search or quick-filter: node names to keep visible, or None when
    # no filter is on or the type list is hidden (draw everything). Mirrors
    # the type list's own matching, except In View: it only narrows the list,
    # because hiding or dimming everything outside the editor viewport would
    # defeat the minimap's purpose. The corner match count includes In View and
    # is published by the type-list cache build instead, which rebuilds on view
    # changes too.
    filter_names = None
    if list_visible:
        type_stats = tree_data.get("type_stats") or {}
        type_nodes = tree_data.get("type_nodes") or {}
        keep = filter_chip_nodes(
            type_nodes,
            minimap_state.list.chips - {CHIP_IN_VIEW},
            tree_data.get("type_node_traits") or {},
            tree_data.get("type_node_bounds") or {},
        )
        if keep is not None:
            type_stats, type_nodes = narrow_by_chips(type_stats, type_nodes, keep)
        if query:
            filter_names = filter_matching_nodes(
                type_stats,
                type_nodes,
                query,
                tree_data.get("type_search_terms") or None,
                exact_match=search_exact_match,
                case_sensitive=search_case_sensitive,
                labels_only=search_labels_only,
            )
        elif keep is not None:
            filter_names = keep
    elif minimap_state.list.matched_count is not None:
        # The list is hidden: drop any stale count so the corner text never
        # keeps a parenthetical from the last time the list was open.
        minimap_state.list.matched_count = None
    # Recorded for the dynamic hover highlight, which skips filtered-out
    # nodes exactly like the baked highlight used to.
    minimap_state.cache.filter_names = filter_names

    # Cull window in baked space: the map interior plus slack for anchor
    # drift between rebuilds (nodes outside never reach the GPU batches).
    pivot_baked_x = (tree_center_x - origin_x) * bake_scale
    pivot_baked_y = (tree_center_y - origin_y) * bake_scale
    cull_left = map_x - CULL_MARGIN_PX - map_anchor_x + pivot_baked_x
    cull_right = map_x + map_w + CULL_MARGIN_PX - map_anchor_x + pivot_baked_x
    cull_bottom = map_y - CULL_MARGIN_PX - map_anchor_y + pivot_baked_y
    cull_top = map_y + map_h + CULL_MARGIN_PX - map_anchor_y + pivot_baked_y

    all_pos_fill = []
    all_uv_fill = []
    all_half_size_fill = []
    all_radius_fill = []
    all_color_fill = []

    all_pos_border = []
    all_uv_border = []
    all_half_size_border = []
    all_radius_border = []
    all_color_border = []
    all_line_width_border = []

    frame_pos_fill = []
    frame_uv_fill = []
    frame_half_size_fill = []
    frame_radius_fill = []
    frame_color_fill = []

    frame_pos_border = []
    frame_uv_border = []
    frame_half_size_border = []
    frame_radius_border = []
    frame_color_border = []
    frame_line_width_border = []

    node_labels = []

    # Scratch attribute aliases: each layer's dicts feed _emit_quad and the
    # matching batch_for_shader call below shares the same underlying lists.
    fill_attr = {
        "pos": all_pos_fill,
        "uv": all_uv_fill,
        "half_size": all_half_size_fill,
        "radius": all_radius_fill,
        "color": all_color_fill,
    }
    frame_fill_attr = {
        "pos": frame_pos_fill,
        "uv": frame_uv_fill,
        "half_size": frame_half_size_fill,
        "radius": frame_radius_fill,
        "color": frame_color_fill,
    }
    border_attr = {
        "pos": all_pos_border,
        "uv": all_uv_border,
        "half_size": all_half_size_border,
        "radius": all_radius_border,
        "color": all_color_border,
        "line_width": all_line_width_border,
    }
    frame_border_attr = {
        "pos": frame_pos_border,
        "uv": frame_uv_border,
        "half_size": frame_half_size_border,
        "radius": frame_radius_border,
        "color": frame_color_border,
        "line_width": frame_line_width_border,
    }

    ctx = _BakeContext(
        state=minimap_state,
        tree_data=tree_data,
        node_infos=node_infos,
        frame_depths=frame_depths,
        scale=scale,
        bake_scale=bake_scale,
        origin_x=origin_x,
        origin_y=origin_y,
        ui_scale=ui_scale,
        font_id=font_id,
        min_dim=min_dim,
        cull_left=cull_left,
        cull_right=cull_right,
        cull_bottom=cull_bottom,
        cull_top=cull_top,
        show_borders=show_borders,
        node_backdrop=_srgb_to_linear(_alpha_mul(node_backdrop, master_alpha)),
        frame_backdrop=_srgb_to_linear(_alpha_mul(frame_backdrop, master_alpha)),
        filter_names=filter_names,
        frame_label_entries=frame_label_entries,
        node_labels=node_labels,
        fill_attr=fill_attr,
        frame_fill_attr=frame_fill_attr,
        border_attr=border_attr,
        frame_border_attr=frame_border_attr,
    )
    for info in node_infos:
        _emit_node(ctx, info)

    # Frame labels: resolve collisions, then emit backdrop quads into the
    # frames fill batch and text entries for the manual BLF pass.
    _emit_frame_labels(ctx)

    _bake_rect(ctx, ctx.fill_attr, _get_batch_rect_shader, "backdrops_batch", False)
    _bake_rect(ctx, ctx.border_attr, _get_batch_rect_border_shader, "borders_batch", True)
    _bake_rect(ctx, ctx.frame_fill_attr, _get_batch_rect_shader, "frames_fill_batch", False)
    _bake_rect(ctx, ctx.frame_border_attr, _get_batch_rect_border_shader, "frames_border_batch", True)
    _bake_zone_fills(ctx, show_zone_fills, master_alpha)
    minimap_state.cache.node_labels = node_labels

    # Sockets and reroutes — pills auto-hidden below the minimum scale;
    # socket-ph is shared and measured in a single BLF pass with the labels.
    _bake_sockets(ctx)
    _bake_reroutes(ctx)

    # Wires, markers, and wire highlights get their own cache generations so
    # position-only refreshes (drags) and style-only refreshes (selection,
    # colors) each skip the batches they do not affect. Wires share the same
    # bake_scale as rects so the single content matrix scales both in lockstep;
    # no separate wire tolerance (a larger tolerance would desync wire/node
    # scale between rebuilds). The scale re-check matters: the sticky adoption
    # above may have moved bake_scale after wire_fresh/style_fresh were
    # computed, and a batch baked at the old scale must re-tessellate in this
    # same frame instead of lagging one frame behind the content matrix. A
    # changed cull window moves that window arbitrarily, and view drift past
    # the budget can expose wires the last culled bake dropped, so both force
    # a re-tessellation too.
    if not wire_fresh or minimap_state.cache.wire_scale != bake_scale or cull_changed or wire_drift_stale:
        # When the whole tree fits inside the cull window no wire can be
        # dropped; bake everything and record the bake as unculled so view
        # drift cannot expose a missing wire until the next re-tessellation.
        bounds = tree_data.get("bounds")
        tree_fits = False
        if bounds:
            tree_fits = (
                (bounds[0] - origin_x) * bake_scale >= cull_left
                and (bounds[2] - origin_x) * bake_scale <= cull_right
                and (bounds[1] - origin_y) * bake_scale >= cull_bottom
                and (bounds[3] - origin_y) * bake_scale <= cull_top
            )

        logger.debug(
            "WIRE_BATCH rebuild: geometry_version=%d, curvature=%d, thickness=%.3f, culled=%s",
            shared.geometry_version,
            int(wire_curvature),
            wire_thickness,
            not tree_fits,
        )
        wire_start = time.perf_counter()
        _rebuild_wire_batches(
            minimap_state,
            tree_data,
            origin_x,
            origin_y,
            bake_scale,
            int(wire_curvature),
            wire_thickness,
            filter_names,
            None if tree_fits else (cull_left, cull_right, cull_bottom, cull_top),
        )
        stats.record("wires")
        stats.record_time("wires", time.perf_counter() - wire_start)
        minimap_state.cache.wire_key = wire_key
        minimap_state.cache.wire_scale = bake_scale
        minimap_state.cache.wire_anchor = (map_anchor_x, map_anchor_y)
        minimap_state.cache.wire_unculled = tree_fits
    if not style_fresh or minimap_state.cache.style_scale != bake_scale:
        logger.debug(
            "STYLE_BATCH rebuild: geometry_version=%d, style_version=%d, curvature=%d, thickness=%.3f",
            shared.geometry_version,
            shared.style_version,
            int(wire_curvature),
            wire_thickness,
        )
        marker_start = time.perf_counter()
        _rebuild_marker_highlight_batches(
            minimap_state,
            tree_data,
            origin_x,
            origin_y,
            bake_scale,
            ui_scale,
            min_dim,
            int(wire_curvature),
            wire_thickness,
            filter_names,
            show_borders,
            _alpha_mul(node_outline, master_alpha) if node_outline else None,
        )
        stats.record("markers")
        stats.record_time("markers", time.perf_counter() - marker_start)
        minimap_state.cache.style_key = style_key
        minimap_state.cache.style_scale = bake_scale

    minimap_state.cache.batch_key = key
    minimap_state.cache.batch_scale = bake_scale
    minimap_state.cache.batch_anchor = (map_anchor_x, map_anchor_y)
    minimap_state.cache.batch_cull = cull
    elapsed = time.perf_counter() - rebuild_start
    stats.record_time("content", elapsed)
    logger.debug("BATCH rebuilt in %.2f ms (%s)", elapsed * 1000.0, stats.summary())


def _convert_wire_endpoints(
    items: list[tuple[float, float, float, float]],
    origin_x: float,
    origin_y: float,
    bake_scale: float,
    curvature: float,
    cull: tuple[float, float, float, float] | None = None,
    pad: float = 0.0,
) -> tuple[list[tuple[float, ...]], list[tuple[float, float, float, float]]]:
    """Convert tree-space wire endpoints to baked noodle controls or pill quads.

    When *cull* ``(left, right, bottom, top)`` is given in baked space, wires
    whose full extent misses the window are skipped. The test box spans the
    Bezier control points — the curve stays inside their hull — expanded by
    *pad* for the strip half-width, so a long link crossing the view survives
    even when both endpoints are outside.
    """
    use_curve = curvature > 1e-6
    controls: list[tuple[float, ...]] = []
    pills: list[tuple[float, float, float, float]] = []
    if cull is not None:
        cull_left, cull_right, cull_bottom, cull_top = cull
    for out_x, out_y, in_x, in_y in items:
        x1 = (out_x - origin_x) * bake_scale
        y1 = (out_y - origin_y) * bake_scale
        x2 = (in_x - origin_x) * bake_scale
        y2 = (in_y - origin_y) * bake_scale
        dx = x2 - x1
        dy = y2 - y1
        if math.hypot(dx, dy) < 0.5:
            continue
        if use_curve:
            # Cubic Bezier matching Blender's node link type (ease-out /
            # ease-in): horizontal handles whose length scales with the
            # horizontal span only, reduced near-horizontal links by the same
            # slope clamp as ``calculate_inner_link_bezier_points``
            # (``factor = min(1.0, slope * (4.5 - 0.25 * curving))``).
            slope = (abs(dy) / abs(dx)) if abs(dx) > 1e-9 else 0.0
            factor = min(1.0, slope * (4.5 - 0.25 * curvature))
            dist_h = curvature * 0.10 * abs(dx) * factor
            if cull is not None:
                # Backward links push the handles away from the far endpoint,
                # so the control box can exceed the endpoint box on both sides.
                # Handles are horizontal; y stays within the endpoints.
                lo_x = min(x1, x2 - dist_h) - pad
                hi_x = max(x1 + dist_h, x2) + pad
                lo_y = min(y1, y2) - pad
                hi_y = max(y1, y2) + pad
                if hi_x < cull_left or lo_x > cull_right or hi_y < cull_bottom or lo_y > cull_top:
                    continue
            controls.append((x1, y1, x1 + dist_h, y1, x2 - dist_h, y2, x2, y2))
        else:
            if cull is not None:
                # The pill spans exactly the endpoint segment, so the endpoint
                # box bounds it.
                if (
                    max(x1, x2) + pad < cull_left
                    or min(x1, x2) - pad > cull_right
                    or max(y1, y2) + pad < cull_bottom
                    or min(y1, y2) - pad > cull_top
                ):
                    continue
            length = math.hypot(dx, dy)
            angle = math.atan2(dy, dx)
            mid_x = (x1 + x2) * 0.5
            mid_y = (y1 + y2) * 0.5
            pills.append((mid_x, mid_y, length, angle))
    return controls, pills


def _bake_dashed_group(
    items: list[tuple[float, float, float, float]] | list[tuple[float, ...]],
    origin_x: float,
    origin_y: float,
    bake_scale: float,
    curvature: float,
    thickness: float,
    dash_len: float,
    dash_gap: float,
    color,
    cull: tuple[float, float, float, float] | None = None,
    pad: float = 0.0,
) -> list[tuple]:
    """Bake one color group of dashed wire segments into wire batch entries.

    Curved wires bake the full arc-length curve as static geometry; straight
    wires keep a single pill quad per segment. Both carry the dash lengths so
    the shader can mask the pattern. *cull* and *pad* forward to the endpoint
    conversion like the solid wires.
    """
    use_curve = curvature > 1e-6
    half_thickness = thickness * 0.5
    if use_curve:
        controls, _pills = _convert_wire_endpoints(items, origin_x, origin_y, bake_scale, curvature, cull, pad)
        if not controls:
            return []
        _shader, batch = _build_noodle_batch(controls, half_thickness)
        if batch is None:
            return []
        return [(color, batch, half_thickness, dash_len, dash_gap)]
    pills = _convert_wire_endpoints(items, origin_x, origin_y, bake_scale, curvature, cull, pad)[1]
    if not pills:
        return []
    _shader, batch = _build_pill_batch(pills, thickness)
    if batch is None:
        return []
    return [(color, batch, half_thickness, dash_len, dash_gap)]


def _resolve_wire_item_sets(tree_data: dict, filter_names: frozenset[str] | None) -> tuple[dict, dict, list, list]:
    """Return the four wire item sets, resolving them under an active filter.

    With no filter the pre-grouped per-color items compiled with the tree are
    used verbatim; under a filter the links are re-resolved from raw links so
    a link stays visible while either endpoint node matches.
    """
    if filter_names is not None:
        raw_links = tree_data.get("raw_links") or []
        out_pos = tree_data.get("out_pos") or {}
        in_pos = tree_data.get("in_pos") or {}
        highlight_names = tree_data.get("highlight_link_names")
        dashed_keys = tree_data.get("dashed_keys")
        # A reroute that does not match the filter is dimmed and its wires
        # are hidden with it, even when the node on the other end matches.
        reroute_names = frozenset(tree_data.get("reroute_meta") or {}) | frozenset(
            tree_data.get("reroute_by_name") or {}
        )
        hidden_reroutes = reroute_names - filter_names
        filtered_links = [
            link
            for link in raw_links
            if (link[0] in filter_names or link[2] in filter_names)
            and link[0] not in hidden_reroutes
            and link[2] not in hidden_reroutes
        ]
        return _resolve_wire_items(filtered_links, out_pos, in_pos, highlight_names, dashed_keys)
    return (
        tree_data["wire_items"],
        tree_data.get("wire_dashed_items") or {},
        tree_data.get("wire_highlight_items") or [],
        tree_data.get("wire_highlight_dashed_items") or [],
    )


def _rebuild_wire_batches(
    minimap_state: MinimapState,
    tree_data: dict,
    origin_x: float,
    origin_y: float,
    bake_scale: float,
    wire_curvature: int = 5,
    wire_thickness: float = 1.0,
    filter_names: frozenset[str] | None = None,
    cull: tuple[float, float, float, float] | None = None,
) -> None:
    """Bake the regular wire batches (the geometry generation only).

    Selection and color changes never touch these: they ride
    geometry_version, so a style-only diff skips the O(links) re-tessellation.
    *cull* ``(left, right, bottom, top)`` in baked space drops wires whose
    full extent — endpoints plus Bezier handle reach, padded by the strip
    half-width — misses the window, so a zoomed-in bake costs what is visible.
    """
    # Wires — cubic noodle strips when curvature is on, straight pills at 0.
    # The user wire_thickness multiplier scales the baked thickness.
    thickness = max(1.6, 2.0 * bake_scale) * wire_thickness
    curvature = float(wire_curvature)
    use_curve = curvature > 1e-6
    # The cull pad covers the widest strip half-width (solid and dashed share
    # one thickness) plus a pixel of float slack.
    pad = thickness * 0.5 + 1.0
    wire_batches: list[tuple] = []
    per_color_wires: dict[Any, list[tuple[float, float, float, float, float, float, float, float]]] = {}

    wire_items, wire_dashed_items, _, _ = _resolve_wire_item_sets(tree_data, filter_names)

    for color, items in wire_items.items():
        group_controls, group_pills = _convert_wire_endpoints(
            items, origin_x, origin_y, bake_scale, curvature, cull, pad
        )
        if use_curve and group_controls:
            per_color_wires[color] = group_controls
        elif group_pills:
            _shader, batch = _build_pill_batch(group_pills, thickness)
            if batch is not None:
                wire_batches.append((color, batch, thickness * 0.5))

    dash_len = max(3.0, 4.0 * bake_scale)
    dash_gap = max(2.0, dash_len / 3.0)
    # Dashed wires for field / modifier sockets — reuse the same batch list
    # so content_draw draws them without any changes. The dash pattern is a
    # shader uniform for straight (one pill per segment) and curved batches
    # alike, keeping dashed wires as cheap to bake as solid ones.
    for color, items in wire_dashed_items.items():
        wire_batches.extend(
            _bake_dashed_group(
                items, origin_x, origin_y, bake_scale, curvature, thickness, dash_len, dash_gap, color, cull, pad
            )
        )

    if use_curve:
        for color, controls in per_color_wires.items():
            half_thickness = thickness * 0.5
            _shader, batch = _build_noodle_batch(controls, half_thickness)
            if batch is not None:
                wire_batches.append((color, batch, half_thickness))
    minimap_state.cache.wire_batches = wire_batches


def _rebuild_marker_highlight_batches(
    minimap_state: MinimapState,
    tree_data: dict,
    origin_x: float,
    origin_y: float,
    bake_scale: float,
    ui_scale: float,
    min_dim: float,
    wire_curvature: int = 5,
    wire_thickness: float = 1.0,
    filter_names: frozenset[str] | None = None,
    show_borders: bool = True,
    marker_border_color: tuple | None = None,
) -> None:
    """Bake group markers and the selected-node wire highlight batches.

    Both repaint on style-only changes (selection, mute, colors), so they ride
    the style generation together while the regular wires stay baked.
    """
    thickness = max(1.6, 2.0 * bake_scale) * wire_thickness
    curvature = float(wire_curvature)
    use_curve = curvature > 1e-6
    dash_len = max(3.0, 4.0 * bake_scale)
    dash_gap = max(2.0, dash_len / 3.0)

    _, _, wire_highlight_items, wire_highlight_dashed_items = _resolve_wire_item_sets(tree_data, filter_names)

    # Wires connected to selected nodes — one thicker batch drawn over the
    # regular wires in the theme selection color (see tree_compile).
    highlight_batches: list[tuple] = []
    if wire_highlight_items:
        highlight_thickness = thickness * 1.5
        h_controls, h_pills = _convert_wire_endpoints(wire_highlight_items, origin_x, origin_y, bake_scale, curvature)
        if use_curve and h_controls:
            _shader, batch = _build_noodle_batch(h_controls, highlight_thickness * 0.5)
            if batch is not None:
                highlight_batches.append((batch, highlight_thickness * 0.5))
        elif h_pills:
            _shader, batch = _build_pill_batch(h_pills, highlight_thickness)
            if batch is not None:
                highlight_batches.append((batch, highlight_thickness * 0.5))

    # Dashed highlight wires
    if wire_highlight_dashed_items:
        highlight_thickness = thickness * 1.5
        for entry in _bake_dashed_group(
            wire_highlight_dashed_items,
            origin_x,
            origin_y,
            bake_scale,
            curvature,
            highlight_thickness,
            dash_len,
            dash_gap,
            None,
        ):
            highlight_batches.append((entry[1], entry[2], entry[3], entry[4]))
    minimap_state.cache.wire_highlight_batch = highlight_batches if highlight_batches else None

    # Group node underline markers — one per-vertex-colored rect batch,
    # so all marker colors plus the optional border underlay share a draw.
    if filter_names is not None:
        # Rebuild markers from node infos so group nodes hidden by the
        # search drop their underline too (markers carry no names).
        grouped_markers: dict = {}
        for info in tree_data.get("node_infos") or []:
            if info.get("name") not in filter_names:
                continue
            marker_col = info.get("group_marker_col")
            if marker_col:
                grouped_markers.setdefault(marker_col, []).append(
                    (info["tree_x"] + info["tree_w"] / 2, info["tree_y"], info["tree_w"])
                )
        group_markers = grouped_markers
    else:
        group_markers = tree_data.get("group_markers")
    if group_markers:
        # Footer strip below the node bottom: thickness and gap scale with
        # the zoom like node geometry, thickness floored to stay visible.
        # Corner rounding follows the node body (mirrors the non-frame
        # node_r in _emit_node) so the strip ends stay aligned with the
        # node edges instead of bulging past them like a full pill.
        marker_thickness = max(2.0, GROUP_MARKER_THICKNESS * bake_scale)
        half_h = marker_thickness / 2
        marker_gap = GROUP_MARKER_GAP * bake_scale
        node_radius = NODE_ROUNDNESS_DEFAULT * 4 * ui_scale * bake_scale
        strip_radius = min(node_radius, half_h)
        pad = 0.5
        marker_pos: list[tuple[float, float, float]] = []
        marker_uv: list[tuple[float, float]] = []
        marker_half_size: list[tuple[float, float]] = []
        marker_radius: list[float] = []
        marker_color_list: list[tuple[float, float, float, float]] = []
        marker_attr = {
            "pos": marker_pos,
            "uv": marker_uv,
            "half_size": marker_half_size,
            "radius": marker_radius,
            "color": marker_color_list,
        }
        marker_items: list[tuple[tuple, list[tuple[float, float, float]]]] = []
        for color, items in group_markers.items():
            geometry: list[tuple[float, float, float]] = []
            for x_mid, y_bot, length in items:
                marker_len = length * bake_scale
                if marker_len < min_dim:
                    continue
                marker_baked_x = (x_mid - origin_x) * bake_scale
                # Baked space is Y-up: below the node means smaller Y.
                marker_baked_y = (y_bot - origin_y) * bake_scale - marker_gap - half_h
                geometry.append((marker_baked_x, marker_baked_y, marker_len))
            if geometry:
                marker_items.append((color, geometry))
        for color, geometry in marker_items:
            linear = _srgb_to_linear(color)
            for marker_baked_x, marker_baked_y, marker_len in geometry:
                half_w = marker_len / 2
                _emit_quad(
                    marker_attr,
                    marker_baked_x - half_w,
                    marker_baked_y - half_h,
                    marker_baked_x + half_w,
                    marker_baked_y + half_h,
                    half_w,
                    half_h,
                    strip_radius,
                    linear,
                    half_size=(half_w, half_h),
                )
        if show_borders and marker_border_color and marker_items:
            border = _srgb_to_linear(marker_border_color)
            for _color, geometry in marker_items:
                for marker_baked_x, marker_baked_y, marker_len in geometry:
                    half_w = marker_len / 2 + pad
                    half_h_border = half_h + pad
                    _emit_quad(
                        marker_attr,
                        marker_baked_x - half_w,
                        marker_baked_y - half_h_border,
                        marker_baked_x + half_w,
                        marker_baked_y + half_h_border,
                        half_w,
                        half_h_border,
                        min(node_radius + pad, half_h_border),
                        border,
                        half_size=(half_w, half_h_border),
                    )
        if marker_pos:
            minimap_state.cache.marker_batch = batch_for_shader(
                _get_batch_rect_shader(),
                "TRIS",
                {
                    "pos": marker_pos,
                    "uv": marker_uv,
                    "halfSize": marker_half_size,
                    "radius": marker_radius,
                    "color": marker_color_list,
                },
                indices=_create_quad_indices(len(marker_pos) // 4),
            )
        else:
            minimap_state.cache.marker_batch = None
    else:
        minimap_state.cache.marker_batch = None
