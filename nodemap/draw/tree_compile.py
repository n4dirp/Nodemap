"""Provide tree compilation and incremental position updates."""

import logging

import bpy

from .. import __package__ as base_package
from ..core.compact_label import _compact_node_label
from ..core.constants import (
    MUTE_ALPHA,
    NODE_ROUNDNESS_DEFAULT,
    TRACE_LEVEL,
    ZONE_INPUT_BL_IDNAMES,
    ZONE_IO_TRIM,
)
from ..core.helpers import _get_node_dims
from ..core.list_filter import (
    TRAIT_FRAME,
    TRAIT_GROUP,
    TRAIT_HIDDEN,
    TRAIT_MUTED,
    TRAIT_SELECTED,
    TRAIT_UNLINKED,
)
from ..core.node_label import _effective_node_label
from ..core.state import SharedTreeCache
from ..core.theme import (
    _COLOR_TAG_TO_THEME_ATTR,
    _alpha_mul,
    _node_header_color,
    _srgb_to_linear,
    _theme_rgba,
)
from ..geo.transforms import zone_outline

logger = logging.getLogger(base_package)


def _socket_y(body_top: float, body_bot: float, visible_count: int, socket_index: int) -> float:
    """Return the tree-space Y coordinate for a socket at the given index.

    Sockets are evenly spaced along the node body height; a single socket is
    centered.
    """
    body_range = body_top - body_bot
    if body_range <= 0 or visible_count <= 1:
        return (body_top + body_bot) * 0.5
    return body_top - body_range * (socket_index + 1) / (visible_count + 1)


# Socket types that can carry fields in Geometry Nodes (dashed-wire detection).
_SUPPORTS_FIELDS = frozenset({"VALUE", "VECTOR", "RGBA", "BOOLEAN", "INT", "ROTATION", "MENU", "MATRIX", "STRING"})


def _is_move_only_diff(old: tuple | None, current: tuple) -> bool:
    """Return True when two fingerprints differ only in the position-sum slot."""
    return old is not None and len(old) == len(current) and old[:1] == current[:1] and old[2:] == current[2:]


# Fingerprint slots whose difference can move the bake origin or a wire: node
# count, positions, dimensions, link count, and link endpoints. The wire bake
# is laid out around the tree-bounds center, so a count-only change (adding or
# removing an unlinked node) moves every baked coordinate even when no endpoint
# moves — the measured signature cannot see that, the slots can.
_GEOMETRY_DIFF_SLOTS: tuple[int, ...] = (0, 1, 6, 7, 8, 11)


def _is_geometry_diff(old: tuple | None, current: tuple) -> bool:
    """Return True when a fingerprint diff can move the wire bake.

    An unknown or mismatched old fingerprint always counts as geometry: the
    first compile and the settings-driven recompiles (which clear the
    fingerprint) must rebuild everything.
    """
    if old is None or len(old) != len(current):
        return True
    return any(old[index] != current[index] for index in _GEOMETRY_DIFF_SLOTS)


def _wire_geometry_signature(tree_data: dict) -> int:
    """Return a signature of every compiled wire endpoint, zero when there are none.

    The wire bake is keyed on the geometry generation, so the compile measures
    whether the endpoints actually moved instead of inferring it from the
    fingerprint. Fingerprint slots miss edits that move endpoints anyway —
    socket visibility and node collapse change the socket rows without touching
    a slot — and inferring froze the wires while the highlights repainted.

    Only the regular wire lists are signed. Every link lands in them, and the
    highlight lists are a subset picked out of the same segments, so selecting
    a node leaves the signature alone and never re-tessellates the wires.

    This catches the moves the fingerprint slots cannot (socket visibility,
    node collapse); the slots still carry the origin-affecting ones, so the two
    are checked together.
    """
    signature = 0
    for key in ("wire_items", "wire_dashed_items"):
        for segments in (tree_data.get(key) or {}).values():
            for segment in segments:
                signature += hash(segment)
    return signature


def _is_bounds_stable_diff(old: tuple | None, current: tuple) -> bool:
    """Return True when the diff cannot change the tree bounds.

    Bounds depend only on node count, positions, and the hidden/dimension
    sums, so active, selection, mute, and link slots may still differ.
    """
    return old is not None and len(old) == len(current) and old[0] == current[0] and old[5:8] == current[5:8]


def _debounced_compile(
    shared: SharedTreeCache,
    node_tree,
    colors,
    settings,
    master_alpha,
    ui_scale,
    scheduled_fingerprint: tuple,
):
    """Compile tree data after the fingerprint settles, then force a redraw.

    *scheduled_fingerprint* is the snapshot computed by the draw that armed the
    timer, so the settle path does not walk the tree a second time.
    """
    try:
        node_tree.nodes
    except (AttributeError, ReferenceError):
        # The tree went away while the timer was pending; drop the schedule.
        shared.pending_timer = None
        shared.pending_timer_deadline = 0.0
        shared.pending_fingerprint = None
        shared.pending_flush = None
        shared.pending_immediate = False
        return None
    current_fingerprint = scheduled_fingerprint
    old_fingerprint = shared.fingerprint
    unchanged = old_fingerprint == current_fingerprint
    trace = logger.isEnabledFor(TRACE_LEVEL)
    if not unchanged:
        logger.debug("FINGERPRINT changed: %s -> %s", old_fingerprint, current_fingerprint)
    if unchanged and not shared.pending_settle_flush:
        shared.pending_timer = None
        shared.pending_timer_deadline = 0.0
        shared.pending_fingerprint = None
        shared.pending_flush = None
        shared.pending_immediate = False
        if trace:
            logger.trace("SETTLE skip: fingerprint unchanged, nothing pending")
        return None
    applied = False
    path = "compile"
    if unchanged and shared.tree_data:
        # Positions were fully patched by _apply_move_updates; rebaking the
        # frozen wire/marker generation skips the full recompile.
        shared.tree_version += 1
        shared.geometry_version += 1
        applied = True
        path = "settle_bump"
        logger.debug("SETTLE settle_bump: fingerprint unchanged, bumped version=%d", shared.tree_version)
    elif _is_move_only_diff(old_fingerprint, current_fingerprint) and shared.tree_data:
        applied = _apply_move_updates(shared, node_tree, colors, ui_scale)
        if applied:
            shared.fingerprint = current_fingerprint
            # Movement settled: unfreeze wire/marker batches so they snap to
            # the patched positions without a full recompile.
            shared.tree_version += 1
            shared.geometry_version += 1
            path = "move_patch"
            logger.debug("SETTLE move_patch: position-only diff, version=%d", shared.tree_version)
    if not applied:
        previous_signature = shared.wire_signature
        _compile_tree_data(shared, node_tree, colors, settings, master_alpha, ui_scale)
        shared.fingerprint = current_fingerprint
        # Split the wire generation from the style generation: a selection,
        # color, or label-only diff must not re-tessellate the regular wires.
        # The fingerprint slots carry the origin-affecting changes (node count
        # and bounds), the measured signature carries the edits no slot sees,
        # and either one alone means the wires moved.
        if _is_geometry_diff(old_fingerprint, current_fingerprint) or shared.wire_signature != previous_signature:
            shared.geometry_version += 1
        else:
            shared.style_version += 1
        logger.debug(
            "SETTLE compile: full recompile, version=%d geometry=%d style=%d",
            shared.tree_version,
            shared.geometry_version,
            shared.style_version,
        )
    shared.pending_timer = None
    shared.pending_timer_deadline = 0.0
    shared.pending_fingerprint = None
    shared.pending_flush = None
    shared.pending_immediate = False
    shared.pending_settle_flush = False
    if trace:
        logger.trace("SETTLE %s", path)
    from ..core.helpers import redraw_ui

    redraw_ui("NODE_EDITOR")
    return None


def _node_display_meta(node, active_node) -> tuple[str, str, bool, bool]:
    """Return ``(label, tree_name, selected, is_active)`` display metadata for a node.

    Precomputed at compile time so the type list never holds live node proxies
    across frames: reading a property off a deleted node is a use-after-free
    that crashes Blender at the C level.
    """
    try:
        label = _effective_node_label(node) or ""
    except (AttributeError, ReferenceError):
        label = ""
    tree_name = ""
    try:
        tree = getattr(node, "node_tree", None)
        if tree is not None:
            tree_name = getattr(tree, "name", "") or ""
    except (AttributeError, ReferenceError):
        tree_name = ""
    try:
        selected = bool(node.select)
    except (AttributeError, ReferenceError):
        selected = False
    is_active = bool(active_node is not None and node == active_node)
    return label, tree_name, selected, is_active


def _classify_nodes(
    node_tree, ui_scale: float, settings
) -> tuple[dict[int, dict], tuple[float, float, float, float], tuple[float, float], list]:
    """Run the single pre-pass: classify nodes, cache dims/location, compute bounds."""
    nodes = node_tree.nodes
    active_node = nodes.active

    show_frames = settings.show_frames
    show_reroutes = getattr(settings, "show_reroutes", True)

    frames = []
    unselected_nodes = []
    selected_nodes = []
    active_node_item = None
    reroute_nodes: list = []
    node_data: dict[int, dict] = {}

    bounds_min_x = float("inf")
    bounds_min_y = float("inf")
    bounds_max_x = float("-inf")
    bounds_max_y = float("-inf")

    for node in nodes:
        node_ptr = node.as_pointer()
        node_w, node_h = _get_node_dims(node, ui_scale)
        node_loc_abs = node.location_absolute
        loc_x, loc_y = node_loc_abs.x, node_loc_abs.y

        node_data[node_ptr] = {"dims": (node_w, node_h), "loc": (loc_x, loc_y)}

        if loc_x < bounds_min_x:
            bounds_min_x = loc_x
        if loc_y > bounds_max_y:
            bounds_max_y = loc_y
        right_x = loc_x + node_w
        if right_x > bounds_max_x:
            bounds_max_x = right_x
        bottom_y = loc_y - node_h
        if bottom_y < bounds_min_y:
            bounds_min_y = bottom_y

        if node.type == "FRAME":
            if show_frames:
                frames.append(node)
        elif node.type == "REROUTE":
            if show_reroutes:
                reroute_nodes.append(node)
        else:
            if node.select:
                if node == active_node:
                    active_node_item = node
                else:
                    selected_nodes.append(node)
            else:
                unselected_nodes.append(node)

    if bounds_min_x == float("inf"):
        bounds = (0.0, 0.0, 200.0, 200.0)
    else:
        bounds = (bounds_min_x, bounds_min_y, bounds_max_x, bounds_max_y)
    # Stable local-space origin for batch baking (independent of later
    # bound drift so screen transforms stay exact between rebuilds).
    origin = (
        (bounds_min_x + bounds_max_x) / 2,
        (bounds_min_y + bounds_max_y) / 2,
    )

    sorted_items = []
    for node in frames:
        sorted_items.append((node, True))
    for node in unselected_nodes:
        sorted_items.append((node, False))
    for node in selected_nodes:
        sorted_items.append((node, False))
    if active_node_item:
        sorted_items.append((active_node_item, False))

    return node_data, bounds, origin, sorted_items


def _build_node_infos(
    sorted_items, node_data, active_node, linked_output_names, colors, settings, master_alpha
) -> dict:
    """Assemble per-node info, socket dots, wire endpoints, and type stats."""
    # Hoisted settings lookups (avoid repeated attribute lookups in loops)
    show_frames = settings.show_frames
    show_node_labels = settings.show_node_labels
    show_socket_indicators = settings.show_socket_indicators
    show_wires = settings.show_wires
    show_wire_color = settings.show_wire_color
    wire_opacity_mult = settings.wire_opacity
    show_frame_labels = settings.show_frame_labels
    show_node_colors = settings.show_node_colors
    compact_labels = settings.compact_node_labels
    compact_chars = settings.compact_label_chars_per_word
    show_type_list = settings.show_type_list and settings.use_interactive

    def _search_terms(node) -> tuple[str, ...]:
        """Build the searchable terms for a node: name, header title, and tree name.

        A group node without a label falls back to its linked node-tree's name
        in the list display, so that name is a search term too.
        """
        name = node.name
        terms = [name]
        try:
            effective = _effective_node_label(node) or ""
        except (AttributeError, ReferenceError):
            effective = ""
        if effective and effective != name and effective not in terms:
            terms.append(effective)
        try:
            tree = getattr(node, "node_tree", None)
        except (AttributeError, ReferenceError):
            tree = None
        if tree is not None:
            try:
                tree_name = getattr(tree, "name", "") or ""
            except (AttributeError, ReferenceError):
                tree_name = ""
            if tree_name and tree_name != name and tree_name not in terms:
                terms.append(tree_name)
        return tuple(terms)

    group_markers: dict[tuple, list[tuple[float, float, float]]] = {}
    type_counts: dict[str, int] = {}
    type_colors: dict[str, tuple[float, float, float, float]] = {}
    type_nodes: dict[str, list[str]] = {}
    type_search_terms: dict[str, tuple[str, ...]] = {}
    type_node_colors: dict[str, dict[str, tuple[float, float, float, float]]] = {}
    type_selected_counts: dict[str, int] = {}
    type_active_label: str | None = None
    type_node_meta: dict[str, tuple[str, str, bool, bool]] = {}
    type_node_traits: dict[str, int] = {}
    type_node_bounds: dict[str, tuple[float, float, float, float]] = {}

    # Pre-compute theme colors by color_tag (avoids per-node _theme_rgba call)
    color_tag_cache: dict[str, tuple[float, float, float, float]] = {}
    for tag, theme_attr in _COLOR_TAG_TO_THEME_ATTR.items():
        color_tag_cache[tag] = _theme_rgba(f"node_editor.{theme_attr}", colors["node_backdrop"])

    node_infos: list[dict] = []
    default_socket_color = (*colors["wire_color"][:3], master_alpha)
    wire_alpha = master_alpha * wire_opacity_mult
    default_wire_color = _alpha_mul(colors["wire_color"], wire_alpha)
    out_pos: dict[str, dict] = {}
    in_pos: dict[str, dict] = {}
    # Socket draw colors keyed by socket pointer, shared across nodes and
    # persisted so position-only refreshes skip draw_color() calls.
    socket_color_cache: dict[int, tuple[float, float, float, float]] = {}
    # Per-node socket dots so drag refreshes rebuild only the moved nodes;
    # grouped by color afterwards via _group_socket_dots().
    socket_items_by_node: dict[int, list[tuple[tuple, float, float]]] = {}

    for node, is_frame in sorted_items:
        node_ptr = node.as_pointer()
        node_w, node_h = node_data[node_ptr]["dims"]
        top_x, top_y = node_data[node_ptr]["loc"]
        ty = top_y - node_h

        type_node_meta[node.name] = _node_display_meta(node, active_node)

        # Quick-filter traits and bounds, read once here so the list and the
        # canvas never touch live node proxies while filtering.
        traits = 0
        if node.select:
            traits |= TRAIT_SELECTED
        if getattr(node, "mute", False):
            traits |= TRAIT_MUTED
        if getattr(node, "hide", False):
            traits |= TRAIT_HIDDEN
        if not is_frame and len(node.outputs) > 0 and node.name not in linked_output_names:
            traits |= TRAIT_UNLINKED
        if is_frame:
            traits |= TRAIT_FRAME
        type_node_traits[node.name] = traits
        type_node_bounds[node.name] = (top_x, ty, node_w, node_h)

        info: dict = {
            "ptr": node_ptr,
            "tree_x": top_x,
            "tree_y": ty,
            "tree_w": node_w,
            "tree_h": node_h,
            "is_frame": is_frame,
            "border_w": 0.5,
        }

        if is_frame:
            if show_node_colors:
                if node.use_custom_color:
                    custom_color = node.color
                    frame_color = (
                        float(custom_color[0]),
                        float(custom_color[1]),
                        float(custom_color[2]),
                        colors["node_backdrop"][3],
                    )
                else:
                    tag = node.color_tag
                    frame_color = color_tag_cache.get(tag, colors.get("frame_node", colors["node_backdrop"]))
            else:
                frame_color = colors.get("frame_node", colors["node_backdrop"])
            info["fill_color"] = _srgb_to_linear(_alpha_mul(frame_color, master_alpha))

            border_color = frame_color
            if node.select:
                border_color = colors["node_active"] if node == active_node else colors["node_selected"]
            info["border_color"] = _srgb_to_linear(_alpha_mul(border_color, master_alpha))
            info["frame_color"] = frame_color
            info["name"] = node.name
            info["node_r_base"] = NODE_ROUNDNESS_DEFAULT
            if show_type_list and show_frames:
                if "Frame" not in type_counts:
                    type_colors["Frame"] = frame_color
                info["type_label"] = "Frame"
                type_counts["Frame"] = type_counts.get("Frame", 0) + 1
                type_nodes.setdefault("Frame", []).append(node.name)
                type_search_terms[node.name] = _search_terms(node)
                type_node_colors.setdefault("Frame", {})[node.name] = frame_color
                if node.select:
                    type_selected_counts["Frame"] = type_selected_counts.get("Frame", 0) + 1
                if node == active_node:
                    type_active_label = "Frame"
        else:
            if show_node_colors:
                if node.use_custom_color:
                    custom_color = node.color
                    node_color = (
                        float(custom_color[0]),
                        float(custom_color[1]),
                        float(custom_color[2]),
                        colors["node_backdrop"][3],
                    )
                else:
                    tag = node.color_tag
                    node_color = _node_header_color(
                        color_tag_cache.get(tag, colors["node_backdrop"]),
                        colors["node_backdrop"],
                    )
            else:
                node_color = colors["node_backdrop"]
            if show_type_list:
                label = node.bl_label or node.type.replace("_", " ").title()
                if label not in type_counts:
                    type_colors[label] = node_color
                info["type_label"] = label
                type_counts[label] = type_counts.get(label, 0) + 1
                type_nodes.setdefault(label, []).append(node.name)
                type_search_terms[node.name] = _search_terms(node)
                type_node_colors.setdefault(label, {})[node.name] = node_color
                if node.select:
                    type_selected_counts[label] = type_selected_counts.get(label, 0) + 1
                if node == active_node:
                    type_active_label = label
                if node.type == "GROUP" and getattr(node, "node_tree", None) is not None:
                    type_node_traits[node.name] |= TRAIT_GROUP

            if node.mute:
                info["fill_color"] = _srgb_to_linear(_alpha_mul(node_color, MUTE_ALPHA * master_alpha))
            else:
                info["fill_color"] = _srgb_to_linear(_alpha_mul(node_color, master_alpha))

            border_color = colors["node_outline"]
            if node.select:
                border_color = colors["node_active"] if node == active_node else colors["node_selected"]
            border_alpha = master_alpha
            if not node.select:
                border_alpha *= 0.6
            if node.mute:
                border_alpha = MUTE_ALPHA * master_alpha
            info["border_color"] = _srgb_to_linear(_alpha_mul(border_color, border_alpha))
            info["node_r_base"] = NODE_ROUNDNESS_DEFAULT * 2
            info["name"] = node.name

            if node.type == "GROUP":
                marker_base_color = node_color if show_node_colors and not node.select else border_color
                marker_color = _alpha_mul(marker_base_color, border_alpha)
                group_markers.setdefault(marker_color, []).append((top_x + node_w / 2, ty, node_w))
                info["group_marker_col"] = marker_color

        # Labels (tree-space positions computed in build)
        text_alpha = MUTE_ALPHA if node.mute else 1.0
        if is_frame:
            frame_label = node.label
            if frame_label and show_frame_labels:
                # Follow the node-label rule: compact while compact, the full
                # label otherwise.
                if compact_labels:
                    compact = _compact_node_label(frame_label, compact_chars)
                    if compact:
                        frame_label = compact
                text_color = _alpha_mul(colors["node_text"], master_alpha)
                frame_rgba = info["frame_color"]
                bg_label_color = _srgb_to_linear((frame_rgba[0], frame_rgba[1], frame_rgba[2], 0.4 * master_alpha))
                info["frame_label"] = (frame_label, text_color, bg_label_color)
        else:
            if show_node_labels:
                try:
                    label = _effective_node_label(node) or ""
                except (AttributeError, ReferenceError):
                    label = ""
                if not label:
                    label = node.bl_label

                if not compact_labels and label:
                    info["node_label_type"] = "full"
                    info["node_label_text"] = label
                else:
                    compact = _compact_node_label(label, compact_chars)
                    if compact:
                        info["node_label_type"] = "initials"
                        info["node_label_text"] = compact

                info["node_label_color"] = _alpha_mul(colors["node_text"], text_alpha * master_alpha)

        node_infos.append(info)

        if is_frame or node.type == "REROUTE":
            continue

        body_top = top_y
        body_bot = body_top - node_h

        if show_socket_indicators:
            dots: list[tuple[tuple, float, float]] = []
            for is_output, sock_list in [(False, node.inputs), (True, node.outputs)]:
                visible = [s for s in sock_list if getattr(s, "hide", False) is False and getattr(s, "enabled", True)]

                x_base = top_x + (node_w if is_output else 0)
                visible_count = len(visible)
                for socket_index, socket in enumerate(visible):
                    socket_tree_y = _socket_y(body_top, body_bot, visible_count, socket_index)

                    socket_ptr = socket.as_pointer()
                    if socket_ptr not in socket_color_cache:
                        if show_wire_color:
                            try:
                                draw_color_rgba = socket.draw_color(bpy.context, node)
                                socket_color_cache[socket_ptr] = (
                                    float(draw_color_rgba[0]),
                                    float(draw_color_rgba[1]),
                                    float(draw_color_rgba[2]),
                                    master_alpha,
                                )
                            except Exception:
                                socket_color_cache[socket_ptr] = default_socket_color
                        else:
                            socket_color_cache[socket_ptr] = default_socket_color
                    dots.append((socket_color_cache[socket_ptr], x_base, socket_tree_y))
            socket_items_by_node[node_ptr] = dots

        if show_wires:
            visible_outs = [s for s in node.outputs if not getattr(s, "hide", False) and getattr(s, "enabled", True)]
            if visible_outs:
                x_base = top_x + node_w
                visible_count = len(visible_outs)
                out_dict = {}
                for socket_index, socket in enumerate(visible_outs):
                    socket_y = _socket_y(body_top, body_bot, visible_count, socket_index)
                    socket_ptr = socket.as_pointer()
                    if socket_ptr in socket_color_cache:
                        socket_color = socket_color_cache[socket_ptr]
                        wire_color = (socket_color[0], socket_color[1], socket_color[2], wire_alpha)
                    else:
                        wire_color = default_wire_color
                        if show_wire_color:
                            try:
                                draw_color_rgba = socket.draw_color(bpy.context, node)
                                wire_color = (
                                    float(draw_color_rgba[0]),
                                    float(draw_color_rgba[1]),
                                    float(draw_color_rgba[2]),
                                    wire_alpha,
                                )
                            except Exception:
                                pass
                    out_dict[socket.identifier] = (x_base, socket_y, wire_color)
                out_pos[node.name] = out_dict

            visible_ins = [s for s in node.inputs if not getattr(s, "hide", False) and getattr(s, "enabled", True)]
            if visible_ins:
                x_base = top_x
                visible_count = len(visible_ins)
                in_dict = {}
                for socket_index, socket in enumerate(visible_ins):
                    socket_y = _socket_y(body_top, body_bot, visible_count, socket_index)
                    in_dict[socket.identifier] = (x_base, socket_y, default_wire_color)
                in_pos[node.name] = in_dict

    return {
        "node_infos": node_infos,
        "socket_items_by_node": socket_items_by_node,
        "socket_color_cache": socket_color_cache,
        "default_socket_color": default_socket_color,
        "default_wire_color": default_wire_color,
        "out_pos": out_pos,
        "in_pos": in_pos,
        "group_markers": group_markers,
        "type_counts": type_counts,
        "type_colors": type_colors,
        "type_nodes": type_nodes,
        "type_search_terms": type_search_terms,
        "type_node_colors": type_node_colors,
        "type_selected_counts": type_selected_counts,
        "type_active_label": type_active_label,
        "type_node_meta": type_node_meta,
        "type_node_traits": type_node_traits,
        "type_node_bounds": type_node_bounds,
    }


# Zone fill theme key per input node bl_idname (maps to the theme dict key).
_ZONE_COLOR_KEY: dict[str, str] = {
    "GeometryNodeSimulationInput": "zone_simulation",
    "GeometryNodeRepeatInput": "zone_repeat",
    "GeometryNodeForeachGeometryElementInput": "zone_foreach",
    "NodeClosureInput": "zone_closure",
}
_ZONE_INPUT_IDNAMES = frozenset(ZONE_INPUT_BL_IDNAMES)


def _zone_successors(node_tree) -> dict[int, list[int]]:
    """Return the node-pointer -> successor-pointer adjacency for all links."""
    successors: dict[int, list[int]] = {}
    for link in node_tree.links:
        from_node = link.from_node
        to_node = link.to_node
        if not from_node or not to_node:
            continue
        try:
            fptr = from_node.as_pointer()
            tptr = to_node.as_pointer()
        except ReferenceError:
            continue
        successors.setdefault(fptr, []).append(tptr)
    return successors


def _zone_predecessors(node_tree) -> dict[int, list[int]]:
    """Return the node-pointer -> predecessor-pointer adjacency for all links."""
    predecessors: dict[int, list[int]] = {}
    for link in node_tree.links:
        from_node = link.from_node
        to_node = link.to_node
        if not from_node or not to_node:
            continue
        try:
            fptr = from_node.as_pointer()
            tptr = to_node.as_pointer()
        except ReferenceError:
            continue
        predecessors.setdefault(tptr, []).append(fptr)
    return predecessors


def _zone_inputs(node_tree) -> tuple[dict[int, int], dict[int, str]]:
    """Return ``(input_ptr -> output_ptr, input_ptr -> input bl_idname)`` per zone.

    The output node is read from the zone input's ``paired_output`` property,
    the same pairing Blender's own zone discovery uses. Unpaired inputs are
    skipped, since Blender draws no zone for them.
    """
    out_by_input: dict[int, int] = {}
    idname_by_input: dict[int, str] = {}
    for node in node_tree.nodes:
        idname = node.bl_idname
        if idname not in _ZONE_INPUT_IDNAMES:
            continue
        try:
            ptr = node.as_pointer()
        except ReferenceError:
            continue
        idname_by_input[ptr] = idname
        paired_output = getattr(node, "paired_output", None)
        if paired_output is None:
            continue
        try:
            out_by_input[ptr] = paired_output.as_pointer()
        except ReferenceError:
            continue
    return out_by_input, idname_by_input


def _zone_body(
    input_ptr: int,
    output_ptr: int,
    successors: dict[int, list[int]],
    predecessors: dict[int, list[int]],
) -> set[int]:
    """Return the zone body: the nodes on some path from the input to the output.

    The body is the nodes reachable from the input node intersected with the
    nodes that reach the output node, so the outline stops at the zone output
    instead of bleeding into the nodes downstream of it.
    """
    forward: set[int] = set()
    stack = [input_ptr]
    while stack:
        ptr = stack.pop()
        if ptr in forward:
            continue
        forward.add(ptr)
        stack.extend(successors.get(ptr, ()))
    backward: set[int] = set()
    stack = [output_ptr]
    while stack:
        ptr = stack.pop()
        if ptr in backward:
            continue
        backward.add(ptr)
        stack.extend(predecessors.get(ptr, ()))
    # The IO nodes are always part of the zone, even before the pair is linked.
    return (forward & backward) | {input_ptr, output_ptr}


def _compute_zone_bodies(node_tree, node_data, colors, ui_scale) -> list[dict]:
    """Compute zone fill polygons (filleted convex hull) for every zone body.

    The input node contributes its right 75% and the output node its left 75%,
    so the outline hugs the body instead of bulging past the IO nodes.
    """
    node_by_rect: dict[int, tuple[float, float, float, float]] = {}
    for node in node_tree.nodes:
        try:
            ptr = node.as_pointer()
        except ReferenceError:
            continue
        meta = node_data.get(ptr)
        if meta is None:
            continue
        w, h = meta["dims"]
        x, y = meta["loc"]
        node_by_rect[ptr] = (x, y - h, x + w, y)

    out_by_input, idname_by_input = _zone_inputs(node_tree)
    if not idname_by_input:
        return []
    successors = _zone_successors(node_tree)
    predecessors = _zone_predecessors(node_tree)

    fills: list[dict] = []
    seen_bodies: set[frozenset] = set()
    for input_ptr, idname in idname_by_input.items():
        out_ptr = out_by_input.get(input_ptr)
        if out_ptr is None:
            # Unpaired input: Blender draws no zone for incomplete pairs.
            continue
        body = _zone_body(input_ptr, out_ptr, successors, predecessors)
        body_key = frozenset(body)
        if body_key in seen_bodies:
            continue
        seen_bodies.add(body_key)
        node_rects: list[tuple[float, float, float, float]] = []
        for ptr in body:
            rect = node_by_rect.get(ptr)
            if rect is None:
                continue
            x0, y0, x1, y1 = rect
            if ptr == input_ptr:
                x0 = x0 + (x1 - x0) * (1.0 - ZONE_IO_TRIM)
            elif ptr == out_ptr:
                x1 = x0 + (x1 - x0) * ZONE_IO_TRIM
            node_rects.append((x0, y0, x1, y1))
        if not node_rects:
            continue
        color_key = _ZONE_COLOR_KEY.get(idname)
        color = colors.get(color_key) if color_key else None
        if color is None:
            continue
        hull = zone_outline(node_rects, ui_scale)
        if len(hull) < 3:
            continue
        fills.append({"hull": hull, "color": color})
    return fills


def _compile_tree_data(shared: SharedTreeCache, node_tree, colors, settings, master_alpha, ui_scale) -> None:
    """Compute tree-space data for nodes, wires, sockets, and labels.

    Called only when the node tree fingerprint changes. Screen-space transforms
    are not applied here: content batches are baked in map-local space by
    ``_ensure_minimap_batches()`` and placed with a matrix transform. The result
    is stored in ``shared.tree_data`` so every area showing this node tree
    reuses the same compile.
    """
    nodes = node_tree.nodes
    active_node = nodes.active

    tree_data: dict = {}

    # Hoisted settings lookups (avoid repeated attribute lookups in loops)
    show_node_labels = settings.show_node_labels
    show_socket_indicators = settings.show_socket_indicators
    show_reroutes = getattr(settings, "show_reroutes", True)
    show_wires = settings.show_wires
    show_wire_color = settings.show_wire_color
    wire_opacity_mult = settings.wire_opacity
    compact_labels = settings.compact_node_labels
    compact_chars = settings.compact_label_chars_per_word
    wire_alpha = master_alpha * wire_opacity_mult

    node_data, bounds, origin, sorted_items = _classify_nodes(node_tree, ui_scale, settings)
    tree_data["bounds"] = bounds
    tree_data["origin"] = origin

    # Nodes whose output feeds at least one link. The Unlinked trait reads this
    # set, so a dead end with connected inputs still counts as unlinked.
    linked_output_names: set[str] = set()
    for link in node_tree.links:
        from_node = link.from_node
        to_node = link.to_node
        if not from_node or not to_node:
            continue
        linked_output_names.add(from_node.name)

    built = _build_node_infos(sorted_items, node_data, active_node, linked_output_names, colors, settings, master_alpha)
    out_pos = built["out_pos"]
    in_pos = built["in_pos"]
    default_socket_color = built["default_socket_color"]

    type_nodes = built["type_nodes"]
    # Stable child order (by name) so selecting a node — which recompiles
    # and re-iterates node_tree.nodes — never reshuffles the sub-list.
    for _lbl in type_nodes:
        type_nodes[_lbl].sort()

    tree_data["node_infos"] = built["node_infos"]
    tree_data["zone_fills"] = _compute_zone_bodies(node_tree, node_data, colors, ui_scale)
    tree_data["socket_items"] = _group_socket_dots(built["socket_items_by_node"])
    tree_data["socket_ph_base"] = 8.0
    tree_data["group_markers"] = built["group_markers"]
    tree_data["type_stats"] = built["type_counts"]
    tree_data["type_colors"] = built["type_colors"]
    tree_data["type_node_colors"] = built["type_node_colors"]
    tree_data["type_nodes"] = type_nodes
    tree_data["type_search_terms"] = built["type_search_terms"]
    tree_data["type_selected_counts"] = built["type_selected_counts"]
    tree_data["type_active_label"] = built["type_active_label"]
    tree_data["type_node_meta"] = built["type_node_meta"]
    tree_data["type_node_traits"] = built["type_node_traits"]
    tree_data["type_node_bounds"] = built["type_node_bounds"]
    # Position-refresh support (see _apply_move_updates)
    tree_data["out_pos"] = out_pos
    tree_data["in_pos"] = in_pos
    tree_data["socket_draw_colors"] = built["socket_color_cache"]
    tree_data["default_socket_color"] = default_socket_color
    tree_data["default_wire_color"] = built["default_wire_color"]
    tree_data["socket_indicators_on"] = show_socket_indicators
    tree_data["socket_items_by_node"] = built["socket_items_by_node"]

    # ------------------------------------------------------------------
    # REROUTE pills and wire endpoints (shared draw-color pass)
    # ------------------------------------------------------------------
    reroute_meta: dict[str, tuple[float, float, tuple[float, float, float, float]]] = {}
    reroute_items: dict[tuple, list[tuple[float, float]]] = {}
    reroute_by_name: dict[str, tuple[tuple[float, float, float, float], float, float]] = {}
    reroute_half: dict[str, tuple[float, float]] = {}
    reroute_labels_raw: list[dict] = []
    # Per-reroute filter traits, search terms, and display meta; they join the
    # type list as the "Reroute" group and must match like listed nodes.
    reroute_traits: dict[str, int] = {}
    reroute_search_terms: dict[str, tuple[str, ...]] = {}
    reroute_node_meta: dict[str, tuple[str, str, bool, bool]] = {}

    # Single iteration over REROUTE nodes to share the draw_color() call for
    # both pill color (master_alpha) and wire color (wire_alpha). When both
    # toggles are off the loop is skipped entirely.
    if show_reroutes or show_wires:
        for node in nodes:
            if node.type != "REROUTE":
                continue
            node_ptr = node.as_pointer()
            dims = node_data.get(node_ptr)
            if dims is None:
                continue
            node_w, node_h = dims["dims"]
            top_x, top_y = dims["loc"]
            center_x = top_x + node_w / 2
            center_y = top_y - node_h / 2

            # Match reroutes like any other node: same trait flags for the
            # quick filters and the same name/label terms for the query.
            traits = 0
            if node.select:
                traits |= TRAIT_SELECTED
            if getattr(node, "mute", False):
                traits |= TRAIT_MUTED
            if getattr(node, "hide", False):
                traits |= TRAIT_HIDDEN
            if len(node.outputs) > 0 and node.name not in linked_output_names:
                traits |= TRAIT_UNLINKED
            reroute_traits[node.name] = traits
            reroute_node_meta[node.name] = _node_display_meta(node, active_node)
            terms = [node.name]
            effective = _effective_node_label(node) or ""
            if effective and effective != node.name:
                terms.append(effective)
            reroute_search_terms[node.name] = tuple(terms)

            # Resolve color rgb once; derive pill vs wire alpha variants.
            if show_wire_color:
                try:
                    sock = node.outputs[0] if node.outputs else (node.inputs[0] if node.inputs else None)
                    if sock is not None:
                        draw_color_rgba = sock.draw_color(bpy.context, node)
                        rgb = (float(draw_color_rgba[0]), float(draw_color_rgba[1]), float(draw_color_rgba[2]))
                    else:
                        rgb = default_socket_color[:3]
                except Exception:
                    rgb = default_socket_color[:3]
            else:
                rgb = default_socket_color[:3]
            pill_color = (rgb[0], rgb[1], rgb[2], master_alpha)
            wire_color = (rgb[0], rgb[1], rgb[2], wire_alpha)

            if show_wires:
                reroute_meta[node.name] = (node_w / 2, node_h / 2, wire_color)
                out_pos[node.name] = {s.identifier: (center_x, center_y, wire_color) for s in node.outputs}
                in_pos[node.name] = {s.identifier: (center_x, center_y, wire_color) for s in node.inputs}

            if show_reroutes:
                reroute_by_name[node.name] = (pill_color, center_x, center_y)
                reroute_half[node.name] = (node_w / 2, node_h / 2)
                # Record list-filter bounds like any other node so the In View
                # chip can restrict reroutes instead of passing them all.
                tree_data["type_node_bounds"][node.name] = (top_x, top_y - node_h, node_w, node_h)
                reroute_items.setdefault(pill_color, []).append((center_x, center_y))
                if show_node_labels:
                    label = getattr(node, "label", "") or ""
                    if label:
                        if not compact_labels:
                            label_text = label
                        else:
                            compact = _compact_node_label(label, compact_chars)
                            label_text = compact if compact else label
                        if label_text:
                            mute_alpha = MUTE_ALPHA if getattr(node, "mute", False) else 1.0
                            text_color = _alpha_mul(colors["node_text"], mute_alpha * master_alpha)
                            reroute_labels_raw.append(
                                {
                                    "text": label_text,
                                    "tree_x": center_x,
                                    "tree_y": center_y,
                                    "color": text_color,
                                    "node_name": node.name,
                                }
                            )

    tree_data["reroute_meta"] = reroute_meta
    tree_data["reroute_items"] = reroute_items
    tree_data["reroute_by_name"] = reroute_by_name
    tree_data["reroute_half"] = reroute_half
    tree_data["reroute_labels_raw"] = reroute_labels_raw
    tree_data["reroute_on"] = show_reroutes
    tree_data["reroute_traits"] = reroute_traits
    tree_data["reroute_search_terms"] = reroute_search_terms

    # List the reroutes as their own "Reroute" group: merge the per-reroute
    # tables into the list structures so rows, counts, chips, and the query
    # cover them like any other type.
    if show_reroutes and settings.show_type_list and settings.use_interactive and reroute_by_name:
        type_nodes["Reroute"] = sorted(reroute_by_name)
        tree_data["type_stats"]["Reroute"] = len(reroute_by_name)
        tree_data["type_colors"].setdefault("Reroute", next(iter(reroute_by_name.values()))[0])
        tree_data["type_node_colors"].setdefault("Reroute", {}).update(
            {name: pill_color for name, (pill_color, _x, _y) in reroute_by_name.items()}
        )
        tree_data["type_search_terms"].update(reroute_search_terms)
        tree_data["type_node_traits"].update(reroute_traits)
        tree_data["type_node_meta"].update(reroute_node_meta)
        selected = sum(1 for traits in reroute_traits.values() if traits & TRAIT_SELECTED)
        if selected:
            tree_data["type_selected_counts"]["Reroute"] = selected
        if active_node is not None and getattr(active_node, "type", None) == "REROUTE":
            tree_data["type_active_label"] = "Reroute"

    # ------------------------------------------------------------------
    # Wire connections (using wire endpoints)
    # ------------------------------------------------------------------
    show_wire_highlight = show_wires and settings.show_wires_selected
    highlight_names = {node.name for node in nodes if node.select} if show_wire_highlight else None
    show_dashed = getattr(settings, "show_dashed_wires", True)
    if show_wires:
        raw_links, dashed_keys = _extract_raw_links(node_tree, detect_dashed=show_dashed)
    else:
        raw_links = []
        dashed_keys = frozenset()
    wire_items, wire_dashed_items, wire_highlight_items, wire_highlight_dashed_items = _resolve_wire_items(
        raw_links, out_pos, in_pos, highlight_names, dashed_keys
    )

    # Persisted so position-only refreshes skip the links RNA pass entirely
    tree_data["raw_links"] = raw_links
    tree_data["wire_items"] = wire_items
    tree_data["wire_dashed_items"] = wire_dashed_items
    tree_data["highlight_link_names"] = highlight_names
    tree_data["wire_highlight_items"] = wire_highlight_items
    tree_data["wire_highlight_dashed_items"] = wire_highlight_dashed_items
    tree_data["dashed_keys"] = dashed_keys
    tree_data["show_dashed_wires"] = show_dashed
    # Wire opacity influences the highlight at 50% so dimmed wires dim their
    # highlight too (wire_opacity 0.0 → 50% of full, 1.0 → full).
    tree_data["wire_highlight_color"] = (
        _alpha_mul(colors["wire_selected"], master_alpha * (0.5 + 0.5 * wire_opacity_mult))
        if show_wire_highlight
        else None
    )
    # Pre-compute frame nesting depths so the batch baker does not need to.
    frames = [
        (info["ptr"], info["tree_x"], info["tree_y"], info["tree_w"], info["tree_h"])
        for info in tree_data["node_infos"]
        if info["is_frame"]
    ]
    frame_depths: dict[int, int] = {}
    for ptr, x0, y0, w0, h0 in frames:
        depth = 0
        for cptr, cx0, cy0, cw0, ch0 in frames:
            if cptr == ptr or (cw0, ch0) == (w0, h0):
                continue
            if cx0 <= x0 and cy0 <= y0 and cx0 + cw0 >= x0 + w0 and cy0 + ch0 >= y0 + h0:
                depth += 1
        frame_depths[ptr] = depth
    tree_data["frame_depths"] = frame_depths
    shared.wire_signature = _wire_geometry_signature(tree_data)
    shared.tree_data = tree_data
    shared.tree_version += 1
    shared.position_version += 1


def _link_is_dashed(link) -> bool:
    """Return True when a link should be drawn dashed (field sockets in Geometry Nodes).

    Matches Blender's ``node_link_is_field_link`` logic: only in geometry node
    trees, when the from-socket supports fields and its inferred structure type
    is ``Field`` or ``Dynamic``.
    """
    try:
        ntree = link.from_node.id_data
        if not ntree:
            return False
        if ntree.type != "GEOMETRY":
            return False
    except (AttributeError, ReferenceError):
        return False
    from_sock = link.from_socket
    if not from_sock:
        return False
    sock_type = getattr(from_sock, "type", None)
    if sock_type not in _SUPPORTS_FIELDS:
        return False
    inferred = getattr(from_sock, "inferred_structure_type", None)
    is_dashed = inferred in ("FIELD", "DYNAMIC")
    return is_dashed


def _extract_raw_links(node_tree, detect_dashed: bool = True) -> tuple[list[tuple[str, str, str, str]], frozenset]:
    """Extract ``(from_name, from_id, to_name, to_id)`` tuples for all links.

    Also returns a frozenset of link keys that should be drawn dashed. When
    *detect_dashed* is ``False`` that set is empty and all wires render solid.
    """
    raw_links: list[tuple[str, str, str, str]] = []
    dashed_keys: list[tuple[str, str, str, str]] = []
    is_geometry = node_tree.type == "GEOMETRY"
    for link in node_tree.links:
        from_node = link.from_node
        if from_node and from_node.type != "FRAME":
            key = (
                from_node.name,
                link.from_socket.identifier,
                link.to_node.name,
                link.to_socket.identifier,
            )
            raw_links.append(key)
            if detect_dashed and is_geometry and _link_is_dashed(link):
                dashed_keys.append(key)
    return raw_links, frozenset(dashed_keys)


def _resolve_wire_items(
    raw_links: list[tuple[str, str, str, str]],
    out_pos: dict[str, dict],
    in_pos: dict[str, dict],
    highlight_names: set[str] | None = None,
    dashed_keys: frozenset | None = None,
) -> tuple[
    dict[tuple, list[tuple[float, float, float, float]]],
    dict[tuple, list[tuple[float, float, float, float]]],
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float]],
]:
    """Resolve persisted links to per-color wire segments plus selected-node segments."""
    wire_items: dict[tuple, list[tuple[float, float, float, float]]] = {}
    wire_dashed_items: dict[tuple, list[tuple[float, float, float, float]]] = {}
    highlight_items: list[tuple[float, float, float, float]] = []
    highlight_dashed_items: list[tuple[float, float, float, float]] = []
    for from_name, from_id, to_name, to_id in raw_links:
        out_pos_node = out_pos.get(from_name)
        if not out_pos_node:
            continue
        out_tuple = out_pos_node.get(from_id)
        if not out_tuple:
            continue
        in_pos_node = in_pos.get(to_name)
        if not in_pos_node:
            continue
        in_tuple = in_pos_node.get(to_id)
        if not in_tuple:
            continue
        out_x, out_y, wire_color = out_tuple
        in_x, in_y, _ = in_tuple
        segment = (out_x, out_y, in_x, in_y)
        is_dashed = (from_name, from_id, to_name, to_id) in (dashed_keys or frozenset())
        target_dashed = wire_dashed_items if is_dashed else wire_items
        target_dashed.setdefault(wire_color, []).append(segment)
        if highlight_names is not None and (from_name in highlight_names or to_name in highlight_names):
            if is_dashed:
                highlight_dashed_items.append(segment)
            else:
                highlight_items.append(segment)
    return wire_items, wire_dashed_items, highlight_items, highlight_dashed_items


def _group_socket_dots(by_node: dict[int, list[tuple[tuple, float, float]]]) -> dict[tuple, list[tuple[float, float]]]:
    """Group per-node socket dots into color-keyed position lists (pure dict ops)."""
    grouped: dict[tuple, list[tuple[float, float]]] = {}
    for dots in by_node.values():
        for color, x, y in dots:
            grouped.setdefault(color, []).append((x, y))
    return grouped


def _apply_move_updates(shared: SharedTreeCache, node_tree, colors, ui_scale) -> bool:
    """Patch cached tree data in place after pure position changes.

    Returns True when applied; False when cached tables are missing and a full
    recompile is required.
    """
    tree_data = shared.tree_data
    if not tree_data:
        return False
    node_infos = tree_data.get("node_infos")
    out_pos = tree_data.get("out_pos")
    in_pos = tree_data.get("in_pos")
    reroute_meta = tree_data.get("reroute_meta")
    default_socket_color = tree_data.get("default_socket_color")
    default_wire_color = tree_data.get("default_wire_color")
    if node_infos is None or out_pos is None or in_pos is None:
        return False
    if reroute_meta is None or default_socket_color is None or default_wire_color is None:
        return False

    node_info_by_ptr: dict[int, dict] = {}
    for info in node_infos:
        ptr = info.get("ptr")
        if ptr:
            node_info_by_ptr[ptr] = info

    show_indicators = bool(tree_data.get("socket_indicators_on"))
    by_node = tree_data.get("socket_items_by_node")
    sock_colors = tree_data.get("socket_draw_colors") or {}
    if show_indicators and by_node is None:
        return False

    show_reroutes_flag = bool(tree_data.get("reroute_on"))
    reroute_by_name: dict[str, tuple] = tree_data.get("reroute_by_name", {})  # type: ignore[assignment]
    reroute_half: dict[str, tuple[float, float]] = tree_data.get("reroute_half", {})  # type: ignore[assignment]
    reroute_labels_raw: list[dict] = tree_data.get("reroute_labels_raw", [])  # type: ignore[assignment]
    reroute_label_by_name: dict[str, dict] = {}
    if show_reroutes_flag:
        for entry in reroute_labels_raw:
            rname = entry.get("node_name")
            if rname:
                reroute_label_by_name[rname] = entry
    reroute_moved = False

    moved_any = False

    for node in node_tree.nodes:
        node_ptr = node.as_pointer()
        node_loc_abs = node.location_absolute
        node_left_x = node_loc_abs.x
        node_top_y = node_loc_abs.y

        node_type = node.type
        if node_type == "REROUTE":
            reroute_entry = reroute_meta.get(node.name)
            pill_entry = reroute_by_name.get(node.name) if show_reroutes_flag else None
            if reroute_entry or pill_entry:
                if reroute_entry is not None:
                    hw_off, hh_off = reroute_entry[0], reroute_entry[1]
                else:
                    half = reroute_half.get(node.name)
                    if half is None:
                        continue
                    hw_off, hh_off = half
                node_center_x = node_left_x + hw_off
                node_center_y = node_top_y - hh_off
                # Check movement against either wire or pill position.
                moved_reroute = False
                if pill_entry is not None:
                    _, old_cx, old_cy = pill_entry
                    if old_cx != node_center_x or old_cy != node_center_y:
                        moved_reroute = True
                elif reroute_entry is not None:
                    out_entry_tmp = out_pos.get(node.name)
                    in_entry_tmp = in_pos.get(node.name)
                    entry = out_entry_tmp or in_entry_tmp
                    if entry:
                        old_x, old_y, _old_col = next(iter(entry.values()))
                        if old_x != node_center_x or old_y != node_center_y:
                            moved_reroute = True
                if moved_reroute:
                    moved_any = True
                    reroute_moved = True
                if reroute_entry:
                    _, _, wire_color = reroute_entry
                    out_entry = out_pos.get(node.name)
                    in_entry = in_pos.get(node.name)
                    if out_entry is not None:
                        for socket_identifier in out_entry:
                            out_entry[socket_identifier] = (node_center_x, node_center_y, wire_color)
                    if in_entry is not None:
                        for socket_identifier in in_entry:
                            in_entry[socket_identifier] = (node_center_x, node_center_y, wire_color)
                if pill_entry is not None:
                    pill_color, _, _ = pill_entry
                    reroute_by_name[node.name] = (pill_color, node_center_x, node_center_y)
                    label_entry = reroute_label_by_name.get(node.name)
                    if label_entry is not None:
                        label_entry["tree_x"] = node_center_x
                        label_entry["tree_y"] = node_center_y
            continue

        info = node_info_by_ptr.get(node_ptr)
        if info is None:
            continue

        w = info["tree_w"]
        body_top = node_top_y
        body_range = info["tree_h"]
        new_y = body_top - body_range
        # Endpoint and dot geometry only depends on position (dims are
        # unchanged on move-only diffs), so untouched nodes skip all
        # socket RNA; only the moved nodes' dots get rebuilt per node.
        moved = node_left_x != info["tree_x"] or new_y != info["tree_y"]
        info["tree_x"] = node_left_x
        info["tree_y"] = new_y

        if moved:
            # Keep the In View chip's bounds in step with position-only
            # refreshes; a full recompile is not triggered for a drag.
            bounds_by_name = tree_data.get("type_node_bounds")
            if bounds_by_name is not None:
                bounds_by_name[node.name] = (node_left_x, new_y, w, body_range)

        if not moved:
            continue
        moved_any = True

        if node_type == "FRAME":
            continue

        name = node.name
        body_bot = body_top - body_range
        out_entry = out_pos.get(name)
        if out_entry:
            visible_outs = [s for s in node.outputs if not getattr(s, "hide", False) and getattr(s, "enabled", True)]
            x_base = node_left_x + w
            visible_count = len(visible_outs)
            for socket_index, socket in enumerate(visible_outs):
                socket_y = _socket_y(body_top, body_bot, visible_count, socket_index)
                socket_identifier = socket.identifier
                existing = out_entry.get(socket_identifier)
                color = existing[2] if existing else default_wire_color
                out_entry[socket_identifier] = (x_base, socket_y, color)

        in_entry = in_pos.get(name)
        if in_entry:
            visible_ins = [s for s in node.inputs if not getattr(s, "hide", False) and getattr(s, "enabled", True)]
            visible_count = len(visible_ins)
            for socket_index, socket in enumerate(visible_ins):
                socket_y = _socket_y(body_top, body_bot, visible_count, socket_index)
                socket_identifier = socket.identifier
                existing = in_entry.get(socket_identifier)
                color = existing[2] if existing else default_wire_color
                in_entry[socket_identifier] = (node_left_x, socket_y, color)
        if show_indicators:
            dots: list[tuple[tuple, float, float]] = []
            for is_output, sock_list in ((False, node.inputs), (True, node.outputs)):
                visible = [s for s in sock_list if getattr(s, "hide", False) is False and getattr(s, "enabled", True)]
                x_base = node_left_x + (w if is_output else 0.0)
                visible_count = len(visible)
                for socket_index, socket in enumerate(visible):
                    socket_tree_y = _socket_y(body_top, body_bot, visible_count, socket_index)
                    color = sock_colors.get(socket.as_pointer(), default_socket_color)
                    dots.append((color, x_base, socket_tree_y))
                by_node[node_ptr] = dots

    markers: dict[tuple, list[tuple[float, float, float]]] = {}
    for info in node_infos:
        marker_col = info.get("group_marker_col")
        if marker_col:
            markers.setdefault(marker_col, []).append(
                (info["tree_x"] + info["tree_w"] / 2, info["tree_y"], info["tree_w"])
            )
    tree_data["group_markers"] = markers
    if moved_any:
        # Zone fills track node positions: rebuild the hulls from the patched
        # node rects (per-zone colors are unchanged on a pure move).
        zone_data = {
            info["ptr"]: {
                "dims": (info["tree_w"], info["tree_h"]),
                "loc": (info["tree_x"], info["tree_y"] + info["tree_h"]),
            }
            for info in node_infos
        }
        tree_data["zone_fills"] = _compute_zone_bodies(node_tree, zone_data, colors, ui_scale)
        if show_indicators:
            tree_data["socket_items"] = _group_socket_dots(by_node)
        if reroute_moved and show_reroutes_flag:
            # Regroup pills by color from updated by_name (single O(R) pass).
            grouped: dict[tuple, list[tuple[float, float]]] = {}
            for pill_color, cx, cy in reroute_by_name.values():
                grouped.setdefault(pill_color, []).append((cx, cy))
            tree_data["reroute_items"] = grouped
        raw_links = tree_data.get("raw_links")
        if raw_links is None:
            raw_links, _dashed_keys = _extract_raw_links(node_tree)
        highlight_names = tree_data.get("highlight_link_names")
        dashed_keys = tree_data.get("dashed_keys")
        if not tree_data.get("show_dashed_wires", True):
            dashed_keys = frozenset()
        wire_items, wire_dashed_items, wire_highlight_items, wire_highlight_dashed_items = _resolve_wire_items(
            raw_links, out_pos, in_pos, highlight_names, dashed_keys
        )
        tree_data["wire_items"] = wire_items
        tree_data["wire_dashed_items"] = wire_dashed_items
        tree_data["wire_highlight_items"] = wire_highlight_items
        tree_data["wire_highlight_dashed_items"] = wire_highlight_dashed_items
        # Keep the signature in step with the patched endpoints, so the next
        # full compile compares against the moved geometry.
        shared.wire_signature = _wire_geometry_signature(tree_data)
        shared.position_version += 1
    return True
