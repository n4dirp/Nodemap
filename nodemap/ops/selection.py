"""Selection helpers for node editor interaction."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import bpy

from .. import __package__ as base_package
from ..core.constants import BUTTON_SIZE, ELEMENT_GAP
from ..core.helpers import _find_node_at, _get_node_dims, _get_ui_scale, get_addon_preferences
from ..core.list_filter import (
    _ROW_CHILD,
    _ROW_HEADER,
    _iter_type_list_layout,
    filter_chip_nodes,
    filter_matching_nodes,
    filter_type_list,
    flat_type_nodes,
    iter_flat_list_layout,
    narrow_by_chips,
)
from ..geo.transforms import _region_to_tree

if TYPE_CHECKING:
    from bpy.types import Context, Region

    from ..core.state import MinimapState
    from .navigate import NODEMAP_OT_navigate

logger = logging.getLogger(base_package)


def node_select_location(node) -> tuple[float, float]:
    """Tree-space coordinate to emulate a click on *node*.

    Native Blender only selects frame nodes when clicked on their header or
    border, so frames are redirected to their header.
    """
    location = node.location_absolute
    if node.type == "FRAME":
        return location.x + 15, location.y - 15
    w, h = _get_node_dims(node)
    return location.x + w / 2.0, location.y - h / 2.0


def node_fallback_location(node) -> tuple[float, float]:
    """Tree-space point near the node's top-left interior edge.

    Falls inside a collapsed node's header strip whatever its drawn label
    width.
    """
    location = node.location_absolute
    x, y = location.x, location.y
    if node.type == "FRAME":
        return x + 15, y - 15
    return x + 10.0, y - 10.0


def project_tree_to_region(region: Region | None, tree_x: float, tree_y: float) -> tuple[int, int] | None:
    """Project a tree-space point to editor region pixels via view2d.

    View2d coordinates are tree coordinates scaled by the UI scale factor, so
    the point is scaled here first.
    """
    view2d = region.view2d if region else None
    if not view2d:
        return None
    ui = _get_ui_scale()
    pt = view2d.view_to_region(tree_x * ui, tree_y * ui, clip=False)
    if not pt:
        return None
    return int(pt[0]), int(pt[1])


def select_node_via_operator(
    op: NODEMAP_OT_navigate,
    context: Context,
    node,
    extend: bool,
    deselect_all: bool,
) -> bool:
    """Select *node* via the native ``node.select`` operator.

    A native pick keeps Blender's active-node side effects (active output,
    image texture, viewer) that a plain ``node.select`` assignment skips.
    Probes run from the node center to its header edge and each pick is
    verified, so a silent miss retries instead of reporting success. Returns
    False only when no probe selects the node, so callers can fall back to the
    property API.
    """
    if not op._region or not op._region.view2d:
        return False
    probes = [node_select_location(node)]
    fallback = node_fallback_location(node)
    if fallback != probes[0]:
        probes.append(fallback)

    tree_nodes = getattr(getattr(node, "id_data", None), "nodes", None)
    # Snapshot before any probe so a pick that lands on an overlapping node
    # (a frame at low zoom, say) can be reverted instead of joining the
    # selection alongside the intended node.
    keep = {other.name for other in tree_nodes if other.select} if tree_nodes else set()
    for probe_tx, probe_ty in probes:
        projected = project_tree_to_region(op._region, probe_tx, probe_ty)
        if projected is None:
            continue
        proj_x, proj_y = projected
        kwargs: dict = {"extend": extend, "location": (proj_x, proj_y), "deselect_all": deselect_all}
        try:
            with op._override_ctx(context):
                bpy.ops.node.select(**kwargs)
        except Exception as e:
            logger.debug("Failed to select via operator: %s", e)
            continue
        if tree_nodes:
            # Release neighbors an overlapping probe picked up unintentionally.
            for other in tree_nodes:
                if other.select and other.name != node.name and other.name not in keep:
                    other.select = False
        try:
            if not node.select:
                continue
        except ReferenceError:
            return False
        if tree_nodes is not None and tree_nodes.active != node:
            # A probe that landed on a neighbor may have made that neighbor
            # active; the requested node is selected, so make it active too.
            tree_nodes.active = node
        return True
    return False


def handle_click_selection(
    op: NODEMAP_OT_navigate,
    context: Context,
    state: MinimapState,
    frame: bool = False,
    extend: bool = False,
    toggle: bool = False,
) -> None:
    """Handle a click on the minimap: select the node under the cursor.

    *extend* adds the node to the current selection, *toggle* flips its state,
    and *frame* eases the editor onto the node after the selection change.
    """
    space = op._space
    if not space or space.type != "NODE_EDITOR":
        return
    node_tree = space.edit_tree
    if not node_tree or not node_tree.nodes:
        return

    tree_coord = _region_to_tree(op._mouse_x, op._mouse_y, state)
    if tree_coord is None:
        return

    node = _find_node_at(node_tree.nodes, tree_coord[0], tree_coord[1])
    if node:
        if toggle:
            select_single_node(op, context, node.name, toggle=True)
        elif not select_node_via_operator(op, context, node, extend=extend, deselect_all=not extend):
            # Fallback for API changes (may trigger EEVEE compile)
            if extend:
                node.select = not node.select
                if node.select:
                    node_tree.nodes.active = node
            else:
                for n in node_tree.nodes:
                    n.select = False
                node.select = True
                node_tree.nodes.active = node

        if frame:
            if not op._anim.view_selected_animated(context):
                try:
                    with op._override_ctx(context):
                        bpy.ops.node.view_selected()
                except RuntimeError:
                    pass

    state.list.hovered_list_row = None
    state.interaction.hovered_node_id = None
    op._redraw_ui()


def apply_list_range(
    op: NODEMAP_OT_navigate,
    context: Context,
    state: MinimapState,
    target_key: tuple,
    last_row_index: int,
) -> None:
    """Select all visible rows between the last-clicked and *target_key*.

    Replaces the current selection with the contiguous range. The anchor is not
    moved, so repeated Shift-clicks expand from the same origin.
    """
    keys = state.list.visible_row_keys
    index_map = state.list.visible_row_index_map
    target_idx = index_map.get(target_key)
    if target_idx is None:
        # Fallback for stale map.
        try:
            target_idx = keys.index(target_key)
        except ValueError:
            return
    last = last_row_index
    if last < 0 or last >= len(keys):
        lo, hi = target_idx, target_idx
    else:
        lo, hi = min(last, target_idx), max(last, target_idx)

    # Deselect everything first so the range *replaces* the selection.
    space = op._space
    node_tree = space.edit_tree if space else None
    if not node_tree:
        return
    try:
        with op._override_ctx(context):
            bpy.ops.node.select_all(action="DESELECT")
    except RuntimeError:
        pass

    for key_idx in range(lo, hi + 1):
        key = keys[key_idx]
        if key[0] == "header":
            select_type_nodes(op, context, key[1], extend=True)
        elif key[0] == "child":
            node = node_tree.nodes.get(key[2])
            if node:
                if not select_node_via_operator(op, context, node, extend=True, deselect_all=False):
                    node.select = True
    state.list.arrow_key = target_key
    logger.debug("SELECT: range to %s applied", target_key)
    op._redraw_ui()


def select_type_nodes(
    op: NODEMAP_OT_navigate,
    context: Context,
    label: str,
    extend: bool = False,
    toggle: bool = False,
) -> None:
    """Select the visible type-list nodes whose compiled label matches *label*.

    Active quick-filter chips and the search query narrow the selection to the
    same nodes the type list draws. *extend* adds the matches to the current
    selection; *toggle* deselects them all when every match is already
    selected, and selects them otherwise.
    """
    space = op._space
    state = op._state
    if not space or space.type != "NODE_EDITOR" or not state:
        return
    node_tree = space.edit_tree
    if not node_tree:
        return
    addon = get_addon_preferences(context)
    settings = addon.settings if addon else None
    names = _visible_type_names(state, label, settings)
    if not names:
        return

    if toggle:
        all_sel = all((node_tree.nodes.get(n) is not None and node_tree.nodes[n].select) for n in names)
        if all_sel:
            # Deselect only this type group, preserving other selections.
            for name in names:
                node = node_tree.nodes.get(name)
                if node and node.select:
                    node.select = False
            logger.debug("SELECT: type %s deselected (%d nodes)", label, len(names))
            op._redraw_ui()
            return
        extend = True
    deselect = not extend

    if deselect:
        try:
            with op._override_ctx(context):
                bpy.ops.node.select_all(action="DESELECT")
        except RuntimeError:
            pass
    first_node = node_tree.nodes.get(names[0])
    # One native pick gives Blender's active-node side effects for the group's
    # first node; the rest are set directly. Selecting every name through the
    # operator costs a hit-test per node and, at low zoom, can land on an
    # overlapping frame instead of the tiny node.
    if first_node is not None and not select_node_via_operator(
        op, context, first_node, extend=extend, deselect_all=False
    ):
        first_node.select = True
    for name in names[1:]:
        node = node_tree.nodes.get(name)
        if node is not None:
            node.select = True
    if first_node is not None:
        # The native pick already made the first node active; pin it in case a
        # later direct assignment left a different node as the active one.
        node_tree.nodes.active = first_node
    logger.debug("SELECT: type %s selected (%d nodes, extend=%s, toggle=%s)", label, len(names), extend, toggle)
    op._redraw_ui()


def select_single_node(
    op: NODEMAP_OT_navigate,
    context: Context,
    node_name: str,
    extend: bool = False,
    toggle: bool = False,
) -> None:
    """Select only the editor node whose compiled name matches *node_name*.

    *extend* adds the node to the current selection, *toggle* flips its state.
    """
    space = op._space
    state = op._state
    if not space or space.type != "NODE_EDITOR" or not state:
        return
    node_tree = space.edit_tree
    if not node_tree:
        return
    node = node_tree.nodes.get(node_name)
    if not node:
        return
    if toggle:
        node.select = not node.select
        if node.select:
            node_tree.nodes.active = node
    else:
        if not extend:
            try:
                with op._override_ctx(context):
                    bpy.ops.node.select_all(action="DESELECT")
            except RuntimeError:
                pass
        if not select_node_via_operator(op, context, node, extend=extend, deselect_all=False):
            node.select = True
            node_tree.nodes.active = node
    logger.debug("SELECT: node %s selected (extend=%s, toggle=%s)", node_name, extend, toggle)
    op._redraw_ui()


def _find_list_row_index(
    rows: list[tuple],
    label: str,
    node_name: str,
    target_is_child: bool,
) -> int | None:
    """Return the index of *label*'s target row in *rows*, or None.

    The node's own child row is preferred when it is listed; the header row is
    the fallback.
    """
    header_index = None
    child_index = None
    for index, (kind, row_label, row_node_name, _local_y) in enumerate(rows):
        if row_label != label:
            continue
        if kind == _ROW_HEADER:
            if header_index is None:
                header_index = index
        elif kind == _ROW_CHILD and row_node_name == node_name:
            if child_index is None:
                child_index = index
    if target_is_child and child_index is not None:
        return child_index
    if header_index is not None:
        return header_index
    return child_index


def _scroll_list_to_row(
    state: MinimapState,
    row_count: int,
    row_index: int,
    row_h: float,
) -> bool:
    """Scroll the type list to reveal *row_index*; return True when it changed.

    The row is aligned to the nearest viewport edge, so a row one past the edge
    scrolls the list by exactly one row. A row already visible leaves the
    scroll untouched.
    """
    zone_rect = state.list.list_zone_rect
    if zone_rect is None:
        return False
    ui_scale = _get_ui_scale()
    search_h = BUTTON_SIZE * ui_scale
    search_gap = ELEMENT_GAP * ui_scale
    row_pad_v = ui_scale
    chip_h = state.list.chip_row_h
    view_h = max(zone_rect[3] - search_h - search_gap - chip_h - 2 * row_pad_v - ui_scale, row_h)
    scroll_max = max(0.0, row_count * row_h - view_h)

    scroll = state.list.scroll
    row_top = row_index * row_h
    row_bottom = (row_index + 1) * row_h
    if row_top < scroll + view_h and row_bottom > scroll:
        return False

    if row_bottom <= scroll:
        new_scroll = row_top
    else:
        new_scroll = row_bottom - view_h
    new_scroll = min(max(new_scroll, 0.0), scroll_max)
    if new_scroll == scroll:
        return False
    state.list.scroll = new_scroll
    return True


def _list_source(state: MinimapState) -> tuple[dict[str, int], dict[str, list[str]], dict | None]:
    """Return the type stats, children, and search terms the list is built from.

    Active quick-filter chips narrow the same tables the draw pass consumes,
    so keyboard navigation and scroll-to-active never land on rows the list
    filtered out.
    """
    tree_data = state.tree_data() or {}
    type_stats = tree_data.get("type_stats") or {}
    children = tree_data.get("type_nodes") or {}
    search_terms = tree_data.get("type_search_terms") or None
    keep = filter_chip_nodes(
        children,
        state.list.chips,
        tree_data.get("type_node_traits") or {},
        tree_data.get("type_node_bounds") or {},
        state.list.view_rect,
    )
    if keep is not None:
        type_stats, children = narrow_by_chips(type_stats, children, keep)
    return type_stats, children, search_terms


def _visible_type_names(state: MinimapState, label: str, settings) -> list[str]:
    """Return the type's node names currently listed under *label*.

    Chips and the search query narrow the drawn list, so selecting a group
    header uses the same visible subset instead of the full compiled type.
    """
    type_stats, children, search_terms = _list_source(state)
    keep = filter_matching_nodes(
        type_stats,
        children,
        state.list.search_query,
        search_terms=search_terms,
        exact_match=bool(getattr(settings, "search_exact_match", False)),
        case_sensitive=bool(getattr(settings, "search_case_sensitive", False)),
        labels_only=bool(getattr(settings, "search_labels_only", False)),
    )
    names = children.get(label, ())
    if keep is None:
        return list(names)
    return [name for name in names if name in keep]


def _full_list_rows(state: MinimapState, settings) -> list[tuple]:
    """Return all type-list rows as ``(kind, label, node_name)`` in display order.

    Mirrors the row build the draw pass uses, but without viewport culling.
    """
    type_stats, type_nodes, search_terms = _list_source(state)
    exact_match = settings.search_exact_match
    case_sensitive = settings.search_case_sensitive
    labels_only = bool(getattr(settings, "search_labels_only", False))

    if not bool(getattr(settings, "use_group_by_type", True)):
        nodes = flat_type_nodes(
            type_nodes,
            state.list.search_query,
            search_terms=search_terms,
            exact_match=exact_match,
            case_sensitive=case_sensitive,
            labels_only=labels_only,
        )
        row_h = state.list.row_height
        rows = iter_flat_list_layout(nodes, row_h)
        return [(kind, label, node_name) for kind, label, node_name, _local_y in rows]

    visible, effective_expanded, filtered_children = filter_type_list(
        type_stats,
        type_nodes,
        state.list.expanded,
        state.list.search_query,
        search_terms=search_terms,
        exact_match=exact_match,
        case_sensitive=case_sensitive,
        labels_only=labels_only,
    )
    effective_expanded = effective_expanded or set()
    filtered_children = filtered_children or {}

    if not state.list.search_query.strip():
        if settings.type_list_sort == "NAME":
            visible.sort(key=lambda label_count: label_count[0].lower())
        else:
            visible.sort(key=lambda label_count: (-label_count[1], label_count[0]))

    entries: list[tuple[str, str, float, int]] = []
    for entry_label, display_count in visible:
        full_count = type_stats.get(entry_label, display_count)
        entries.append((entry_label, str(display_count), 0.0, full_count))

    row_h = state.list.row_height
    rows = _iter_type_list_layout(entries, filtered_children, effective_expanded, row_h)
    return [(kind, label, node_name) for kind, label, node_name, _local_y in rows]


def handle_list_arrow(
    op: NODEMAP_OT_navigate,
    context: Context,
    state: MinimapState,
    settings,
    direction: int,
) -> bool:
    """Move the type-list selection one row along *direction* and select it.

    *direction* is -1 for up and +1 for down. The walk starts from the editor
    active node's row, falling back to the last arrow-selected row, then to the
    hovered row, then to the list edge. A collapsed group holding the active
    node is expanded first, but only with Follow Active enabled. Return False
    when the list is empty so the caller lets the key pass through to the Node
    Editor.
    """
    rows = _full_list_rows(state, settings)
    if not rows:
        return False

    index_of: dict[tuple, int] = {}
    for row_index, (kind, label, node_name) in enumerate(rows):
        if kind == _ROW_HEADER:
            index_of.setdefault(("header", label), row_index)
        else:
            index_of.setdefault(("child", label, node_name), row_index)

    start = None
    active_label = None
    active_row = None
    node_tree = op._space.edit_tree if op._space else None
    active_node = node_tree.nodes.active if node_tree else None
    if active_node is not None:
        tree_data = state.tree_data() or {}
        type_nodes = tree_data.get("type_nodes") or {}
        for type_label, names in type_nodes.items():
            if active_node.name in names:
                active_label = type_label
                active_row = index_of.get(("child", type_label, active_node.name))
                if active_row is None:
                    active_row = index_of.get(("header", type_label))
                break
    arrow_key = state.list.arrow_key
    if arrow_key is not None and active_label is not None and tuple(arrow_key)[1] == active_label:
        # The walk cursor is inside the active node's group: it stays
        # authoritative so stepping onto a header (which activates the
        # group's first item) still continues past it on the next press
        # instead of bouncing back to that same header.
        start = index_of.get(tuple(arrow_key))
    if start is None:
        start = active_row
    if (
        active_label is not None
        and start is not None
        and start == index_of.get(("header", active_label))
        and bool(getattr(settings, "use_group_by_type", True))
        and not state.list.search_query.strip()
        and bool(getattr(settings, "use_follow_active", False))
    ):
        type_stats = (state.tree_data() or {}).get("type_stats") or {}
        if type_stats.get(active_label, 0) > 1 and active_label not in state.list.expanded:
            # The editor selection lives in a collapsed group: expand it so
            # the walk starts at the active node's own row and steps through
            # the group's items instead of hopping header to header.
            state.list.expanded.add(active_label)
            state.cache.list_key = None
            rows = _full_list_rows(state, settings)
            index_of = {}
            for row_index, (kind, label, node_name) in enumerate(rows):
                if kind == _ROW_HEADER:
                    index_of.setdefault(("header", label), row_index)
                else:
                    index_of.setdefault(("child", label, node_name), row_index)
            start = index_of.get(("child", active_label, active_node.name), index_of.get(("header", active_label)))
    if start is None and arrow_key is not None:
        start = index_of.get(tuple(arrow_key))
    if start is None:
        child_hover = state.list.hovered_list_row
        if child_hover is not None:
            start = index_of.get(("child", child_hover[0], child_hover[1]))
        if start is None and state.list.hovered_type_label is not None:
            start = index_of.get(("header", state.list.hovered_type_label))
    if start is None:
        start = -1 if direction > 0 else len(rows)

    target = min(max(start + direction, 0), len(rows) - 1)
    kind, label, node_name = rows[target]
    if kind == _ROW_HEADER:
        target_key: tuple = ("header", label)
    else:
        target_key = ("child", label, node_name)

    state.request_immediate_compile()
    if kind == _ROW_HEADER:
        state.list.hovered_type_label = label
        state.list.hovered_list_row = None
        state.interaction.hovered_node_id = None
        select_type_nodes(op, context, label)
    else:
        state.list.hovered_type_label = None
        state.list.hovered_list_row = (label, node_name)
        state.interaction.hovered_node_id = node_name
        select_single_node(op, context, node_name)
    _scroll_list_to_row(state, len(rows), target, state.list.row_height)
    state.list.arrow_key = target_key
    op._list_last_row_index = state.list.visible_row_index_map.get(target_key, op._list_last_row_index)
    op._redraw_ui()
    return True


def handle_list_expand(
    op: NODEMAP_OT_navigate,
    context: Context,
    state: MinimapState,
    settings,
    expand: bool,
) -> bool:
    """Collapse or expand the active type-list group and select it.

    *expand* is True for the right arrow and False for the left. Expanding
    selects the group's first child, collapsing selects the group header so the
    active node stays visible. Return False when the list is empty or no active
    group resolves, so the caller lets the key pass through.
    """
    if not bool(getattr(settings, "use_group_by_type", True)):
        return False
    rows = _full_list_rows(state, settings)
    if not rows:
        return False

    index_of: dict[tuple, int] = {}
    for row_index, (kind, label, _node_name) in enumerate(rows):
        if kind == _ROW_HEADER:
            index_of.setdefault(("header", label), row_index)

    label = None
    node_tree = op._space.edit_tree if op._space else None
    active_node = node_tree.nodes.active if node_tree else None
    if active_node is not None:
        tree_data = state.tree_data() or {}
        type_nodes = tree_data.get("type_nodes") or {}
        for type_label, names in type_nodes.items():
            if active_node.name in names:
                if index_of.get(("header", type_label)) is not None:
                    label = type_label
                break
    if label is None:
        arrow_key = state.list.arrow_key
        if arrow_key is not None and index_of.get(("header", arrow_key[1])) is not None:
            label = arrow_key[1]
    if label is None:
        child_hover = state.list.hovered_list_row
        if child_hover is not None and index_of.get(("header", child_hover[0])) is not None:
            label = child_hover[0]
        if label is None and state.list.hovered_type_label is not None:
            if index_of.get(("header", state.list.hovered_type_label)) is not None:
                label = state.list.hovered_type_label
    if label is None:
        return False

    expanded = state.list.expanded

    if expand:
        tree_data = state.tree_data() or {}
        type_stats = tree_data.get("type_stats") or {}
        type_nodes = tree_data.get("type_nodes") or {}
        type_count = type_stats.get(label, len(type_nodes.get(label, ())))
        if type_count <= 1:
            # A single-node group lists no child rows, so expanding it would
            # only pollute ``expanded`` and draw a stray guide line over the
            # following row. Select its header instead.
            select_type_nodes(op, context, label)
            target_key: tuple = ("header", label)
            state.list.hovered_type_label = label
            state.list.hovered_list_row = None
            state.interaction.hovered_node_id = None
            state.list.arrow_key = target_key
            op._list_last_row_index = state.list.visible_row_index_map.get(target_key, op._list_last_row_index)
            op._redraw_ui()
            return True
        changed = label not in expanded
        expanded.add(label)
    else:
        changed = label in expanded
        expanded.discard(label)
    if changed:
        state.cache.list_key = None
    state.request_immediate_compile()
    if expand:
        first_child = None
        for kind, child_label, child_name in _full_list_rows(state, settings):
            if kind != _ROW_HEADER and child_label == label:
                first_child = child_name
                break
        if first_child is None:
            select_type_nodes(op, context, label)
            target_key = ("header", label)
            state.list.hovered_type_label = label
            state.list.hovered_list_row = None
            state.interaction.hovered_node_id = None
        else:
            select_single_node(op, context, first_child)
            target_key = ("child", label, first_child)
            state.list.hovered_type_label = None
            state.list.hovered_list_row = (label, first_child)
            state.interaction.hovered_node_id = first_child
    else:
        select_type_nodes(op, context, label)
        target_key = ("header", label)
        state.list.hovered_type_label = label
        state.list.hovered_list_row = None
        state.interaction.hovered_node_id = None
    state.list.arrow_key = target_key
    op._list_last_row_index = state.list.visible_row_index_map.get(target_key, op._list_last_row_index)
    op._redraw_ui()
    return True


def handle_list_toggle_all(
    op: NODEMAP_OT_navigate,
    context: Context,
    state: MinimapState,
    settings,
) -> bool:
    """Expand or collapse every expandable group in the type list.

    Groups holding more than one node are targeted; all are expanded unless
    every one of them is already expanded. Return False when no group can be
    expanded, so the caller lets the key pass through to the Node Editor.
    """
    if not bool(getattr(settings, "use_group_by_type", True)):
        return False
    type_stats, type_nodes, search_terms = _list_source(state)
    exact_match = settings.search_exact_match
    case_sensitive = settings.search_case_sensitive
    labels_only = bool(getattr(settings, "search_labels_only", False))

    visible, _effective_expanded, _filtered_children = filter_type_list(
        type_stats,
        type_nodes,
        state.list.expanded,
        state.list.search_query,
        search_terms=search_terms,
        exact_match=exact_match,
        case_sensitive=case_sensitive,
        labels_only=labels_only,
    )

    expandable = {label for label, _display_count in visible if type_stats.get(label, 0) > 1}
    if not expandable:
        return False

    # Anchor the top visible row (with its fractional offset) so the view
    # stays put once the row count changes below.
    row_h = state.list.row_height
    old_rows = _full_list_rows(state, settings)
    anchor = None
    anchor_offset = 0.0
    if old_rows and row_h > 0:
        top_index = min(max(int(state.list.scroll / row_h), 0), len(old_rows) - 1)
        anchor = old_rows[top_index]
        anchor_offset = state.list.scroll - top_index * row_h

    if len(state.list.expanded & expandable) == len(expandable):
        state.list.expanded.difference_update(expandable)
    else:
        state.list.expanded.update(expandable)
    state.cache.list_key = None

    if anchor is not None and row_h > 0:
        new_rows = _full_list_rows(state, settings)
        anchor_index = None
        for row_index, row in enumerate(new_rows):
            if row == anchor:
                anchor_index = row_index
                break
        if anchor_index is None and anchor[0] != _ROW_HEADER:
            # A collapsed child row is gone; hold its group header instead.
            for row_index, row in enumerate(new_rows):
                if row[0] == _ROW_HEADER and row[1] == anchor[1]:
                    anchor_index = row_index
                    break
        if anchor_index is not None:
            new_scroll = anchor_index * row_h + anchor_offset
            zone_rect = state.list.list_zone_rect
            if zone_rect is not None:
                ui_scale = _get_ui_scale()
                search_h = BUTTON_SIZE * ui_scale
                search_gap = ELEMENT_GAP * ui_scale
                view_h = max(zone_rect[3] - search_h - search_gap - state.list.chip_row_h - 3 * ui_scale, row_h)
                scroll_max = max(0.0, len(new_rows) * row_h - view_h)
                new_scroll = min(max(new_scroll, 0.0), scroll_max)
            state.list.scroll = new_scroll
    state.request_immediate_compile()
    op._redraw_ui()
    return True


def focus_list_on_active_node(op: NODEMAP_OT_navigate, context: Context) -> None:
    """Expand and scroll the type list to reveal the active node's row.

    No-op when the type list is hidden or there is no active node. The node
    editor view is left untouched.
    """
    prefs = get_addon_preferences(context)
    settings = prefs.settings if prefs else None
    state = op._state
    if settings is None or state is None:
        return
    if state.list.list_width <= 0:
        return
    node_tree = op._space.edit_tree if op._space else None
    if not node_tree:
        return
    active_node = node_tree.nodes.active
    if active_node is None:
        return

    tree_data = state.tree_data() or {}
    type_stats, type_nodes, search_terms = _list_source(state)
    exact_match = settings.search_exact_match
    case_sensitive = settings.search_case_sensitive
    labels_only = bool(getattr(settings, "search_labels_only", False))

    if not bool(getattr(settings, "use_group_by_type", True)):
        nodes = flat_type_nodes(
            type_nodes,
            state.list.search_query,
            search_terms=search_terms,
            exact_match=exact_match,
            case_sensitive=case_sensitive,
            labels_only=labels_only,
        )
        row_h = state.list.row_height
        rows = list(iter_flat_list_layout(nodes, row_h))
        row_index = next(
            (index for index, (_kind, _label, node_name, _local_y) in enumerate(rows) if node_name == active_node.name),
            None,
        )
        if row_index is None:
            return
        if _scroll_list_to_row(state, len(rows), row_index, row_h):
            op._redraw_ui()
        return

    label = None
    for key, names in type_nodes.items():
        if active_node.name in names:
            label = key
            break
    if label is None:
        label = tree_data.get("type_active_label")
    if not label:
        return

    target_is_child = type_stats.get(label, 0) > 1

    changed = False
    if target_is_child and label not in state.list.expanded:
        state.list.expanded.add(label)
        state.cache.list_key = None
        changed = True

    # Rebuild the rows exactly as the next draw pass will so the target index
    # lines up with the rendered layout.
    visible, effective_expanded, filtered_children = filter_type_list(
        type_stats,
        type_nodes,
        state.list.expanded,
        state.list.search_query,
        search_terms=search_terms,
        exact_match=exact_match,
        case_sensitive=case_sensitive,
        labels_only=labels_only,
    )
    effective_expanded = effective_expanded or set()
    filtered_children = filtered_children or {}

    if not state.list.search_query.strip():
        if settings.type_list_sort == "NAME":
            visible.sort(key=lambda label_count: label_count[0].lower())
        else:
            visible.sort(key=lambda label_count: (-label_count[1], label_count[0]))

    entries: list[tuple[str, str, float, int]] = []
    for entry_label, display_count in visible:
        full_count = type_stats.get(entry_label, display_count)
        entries.append((entry_label, str(display_count), 0.0, full_count))

    row_h = state.list.row_height
    rows = list(_iter_type_list_layout(entries, filtered_children, effective_expanded, row_h))
    row_index = _find_list_row_index(rows, label, active_node.name, target_is_child)
    if row_index is None:
        return

    if _scroll_list_to_row(state, len(rows), row_index, row_h):
        changed = True

    if changed:
        op._redraw_ui()


# Marquee modes: what the box does to the selection it meets.
_MARQUEE_REPLACE = "REPLACE"
_MARQUEE_ADD = "ADD"
_MARQUEE_SUBTRACT = "SUBTRACT"


def list_marquee_mode(shift: bool, ctrl: bool) -> str:
    """Return the marquee mode the click modifiers ask for.

    A plain drag owns the selection, Shift adds to it, and Ctrl removes what the
    box covers.
    """
    if ctrl:
        return _MARQUEE_SUBTRACT
    if shift:
        return _MARQUEE_ADD
    return _MARQUEE_REPLACE


def _rects_overlap(ax: float, ay: float, aw: float, ah: float, bx: float, by: float, bw: float, bh: float) -> bool:
    """Return True when two ``(x, y, w, h)`` rects share any area."""
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _marquee_node_names(state: MinimapState, rect: tuple[float, float, float, float], settings) -> set[str]:
    """Return the node names of the type-list rows the region-pixel rect covers.

    A header row contributes every node its type currently lists, so the box
    selects the same set a click on that row would; a child row contributes its
    own node.
    """
    rect_x, rect_y, rect_w, rect_h = rect
    names: set[str] = set()
    labels: list[str] = []
    for row_x, row_y, row_w, row_h, label in state.list.row_rects:
        if _rects_overlap(rect_x, rect_y, rect_w, rect_h, row_x, row_y, row_w, row_h):
            labels.append(label)
    for node_x, node_y, node_w, node_h, _label, node_name in state.list.node_rects:
        if _rects_overlap(rect_x, rect_y, rect_w, rect_h, node_x, node_y, node_w, node_h):
            names.add(node_name)
    for label in labels:
        names.update(_visible_type_names(state, label, settings))
    return names


def _set_node_selection(node_tree, names: set[str], selected: bool) -> None:
    """Assign ``select`` on every listed node, skipping the ones that are gone."""
    for name in names:
        node = node_tree.nodes.get(name)
        if node is not None and node.select != selected:
            node.select = selected


def deselect_all_nodes(op: NODEMAP_OT_navigate, context: Context, state: MinimapState) -> None:
    """Clear the node selection and the type list's range anchor.

    The native pick keeps Blender's own deselect path, and the anchor goes with
    it so a later Shift-click starts a fresh range instead of growing out of a
    row that is no longer selected.
    """
    space = op._space
    if not space or space.type != "NODE_EDITOR" or not space.edit_tree:
        return
    try:
        with op._override_ctx(context):
            bpy.ops.node.select_all(action="DESELECT")
    except RuntimeError:
        pass
    state.list.arrow_key = None


def select_list_marquee(
    op: NODEMAP_OT_navigate,
    context: Context,
    state: MinimapState,
    rect: tuple[float, float, float, float],
    mode: str,
) -> None:
    """Select the type-list rows the marquee rect covers.

    The replacing mode clears the selection first and keeps only the covered
    rows, the adding mode grows it, and the subtracting mode removes the covered
    rows from it.
    """
    space = op._space
    node_tree = space.edit_tree if space else None
    if not node_tree:
        return
    addon = get_addon_preferences(context)
    settings = addon.settings if addon else None
    if settings is None:
        return

    covered = _marquee_node_names(state, rect, settings)
    if mode == _MARQUEE_SUBTRACT:
        _set_node_selection(node_tree, covered, False)
        op._redraw_ui()
        return
    if mode == _MARQUEE_REPLACE:
        deselect_all_nodes(op, context, state)
    _set_node_selection(node_tree, covered, True)
    op._redraw_ui()
