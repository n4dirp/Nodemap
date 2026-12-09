"""Provide per-area minimap state."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import MISSING, dataclass, field
from enum import StrEnum
from typing import Any

import bpy
from bpy.app.handlers import persistent
from bpy.types import Operator

from .. import __package__ as base_package
from .constants import CONTENT_PADDING, INTERACTION_POLL_SECS, SNAPSHOT_FALLBACK_SECS, SNAPSHOT_REFRESH_INTERVAL
from .helpers import get_addon_preferences, redraw_ui

logger = logging.getLogger(base_package)

Rect = tuple[float, float, float, float]
Vec2 = tuple[float, float]
# Type-list row hit rects: (x, y, w, h) plus the row label; child rows add the node name.
RowHit = tuple[float, float, float, float, str]
NodeRowHit = tuple[float, float, float, float, str, str]

# Guard flag: set True during handle drags to suppress property update
# callbacks, preventing tree_data invalidation and the resulting one-frame
# content flash.
_suppress_update = False


@contextmanager
def suppress_update_callbacks():
    """Suppress property update callbacks while the context is active.

    Restores the previous value instead of clearing the flag, so a gesture that
    nests another suppression keeps the outer one in effect on the way out.
    """
    global _suppress_update
    previous = _suppress_update
    _suppress_update = True
    try:
        yield
    finally:
        _suppress_update = previous


class ResizeHandle(StrEnum):
    """Identify which minimap edge or corner a resize grab is attached to."""

    LIST = "LIST"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    TOP = "TOP"
    BOTTOM = "BOTTOM"
    TOP_LEFT = "TOP_LEFT"
    TOP_RIGHT = "TOP_RIGHT"
    BOTTOM_LEFT = "BOTTOM_LEFT"
    BOTTOM_RIGHT = "BOTTOM_RIGHT"


@dataclass
class ScrollbarState:
    """Store hover, drag, proximity, and geometry for one scrollbar.

    The draw pass records the track and thumb rects each frame; the modal
    reads them for hit-tests and dragging. ``proximity`` is the quantized
    0..1 cursor distance factor the bar grows with.
    """

    hovered: bool = False
    dragging: bool = False
    proximity: float = 0.0
    thumb: Rect | None = None
    track: Rect | None = None


@dataclass
class ViewState:
    """Store viewport geometry and zoom for the minimap content rect."""

    rect: Rect = (0.0, 0.0, 0.0, 0.0)
    tree_bounds: Rect = (0.0, 0.0, 0.0, 0.0)
    raw_tree_bounds: Rect | None = None
    snapshot_selected_bounds: Rect | None = None
    outer_margin: float = 10.0
    inner_padding: float = CONTENT_PADDING
    # Height reserved above the content for the button row; keeps framed
    # content clear of the buttons without clipping what is drawn there.
    button_inset: float = 0.0
    map_scale: float = 1.0
    user_zoom: float = 1.0
    anchor_zoom: float = 1.0
    pan: Vec2 = (0.0, 0.0)
    # Tree-space rect the minimap is framed to. It is the single source of
    # truth for the framing: whenever the content rect changes (type list
    # toggle or drag, panel resize, placement flip) the zoom and pan are
    # re-fitted from it, so both type-list modes show the same world rect.
    framed_rect: Rect | None = None
    # Content-rect inset the framed rect was fitted with in pixels, so a later
    # re-fit keeps the same margin instead of snapping flush to the outline.
    framed_inset_px: float = 0.0
    # Content-rect size the last fit was made against; a difference means the
    # view must be re-fitted for this frame.
    framed_key: tuple[float, float] | None = None
    # True while the framed rect is a whole-tree frame. The tree bounds carry a
    # label margin that scales with the map height, so a frame fitted on one
    # panel size leaves the other size's bounds a few pixels outside the view
    # and raises the scrollbars; a re-fit then covers the current bounds too.
    framed_whole_tree: bool = False
    # The (zoom, pan) pair the framing logic last wrote. Any other pair means
    # an interaction moved the view, which then becomes the framed rect.
    authored_view: tuple[float, Vec2] | None = None
    width_clamped: bool = False
    height_clamped: bool = False
    moving: bool = False
    snapped: bool = False
    # Scrollbar geometry and interaction: the draw pass records the
    # track/thumb rects and the modal reads them for hover, grabbing, and panning.
    scrollbar: ScrollbarState = field(default_factory=ScrollbarState)
    h_scrollbar: ScrollbarState = field(default_factory=ScrollbarState)


@dataclass
class ButtonState:
    """Store hit rects and hover for the minimap frame buttons."""

    rects: dict[str, Rect] = field(default_factory=dict)
    hovered_button_id: str | None = None
    pressed_button_id: str | None = None
    # Auto-hide: True while the button chrome is hidden because the minimap
    # lost focus (pointer away and no interaction); hide_timer holds the
    # pending one-shot delay timer that flips this on.
    auto_hidden: bool = False
    hide_timer: Any = None


@dataclass
class InteractionState:
    """Store transient hover and press state for minimap interaction."""

    # True while the cursor sits anywhere inside the panel rect.
    hovered_minimap: bool = False
    # True while the cursor sits over the node map area (the content rect
    # inside the panel), so the map outline can light up on its own instead of
    # following the whole panel.
    hovered_map_content: bool = False
    # True while a map pan is running (middle-drag, left-drag pan, or the
    # inertia glide that follows either), so the map outline stays lit even once
    # the cursor drags off the map or stops moving.
    map_gesture_active: bool = False
    hovered_node_id: str | None = None
    hovered_handle: ResizeHandle | None = None
    resize_active: ResizeHandle | None = None
    pressed: bool = False
    marquee_active: bool = False
    marquee_start: tuple[int, int] | None = None
    marquee_end: tuple[int, int] | None = None


@dataclass
class ListState:
    """Store geometry and animation state for the node-type list zone."""

    list_width: float = 0.0
    # Zone placement for the current frame: "LEFT" (default) or "TOP" when the
    # position preference (or Auto on a tall minimap) moves the list on top.
    list_placement: str = "LEFT"
    search_query: str = ""
    search_cursor: int = 0
    search_focused: bool = False
    search_hovered: bool = False
    search_esc_armed: bool = False
    search_rect: Rect | None = None
    search_text_start_x: float = 0.0
    search_clear_rect: Rect | None = None
    search_clear_hovered: bool = False
    # Quick-filter chips: active ids, last laid-out hit rects, and hover.
    chips: set[str] = field(default_factory=set)
    chip_rects: dict[str, Rect] = field(default_factory=dict)
    hovered_chip: str | None = None
    # Laid-out height of the chip row, zero when the row is hidden.
    chip_row_h: float = 0.0
    # Nodes the active search and quick-filter chips keep, In View included,
    # None when no filter is on or the list is hidden. Published by the
    # type-list cache build (rebuilds on view pans too) and cleared by the
    # batch bake while the list is hidden; read by the corner node-count text.
    matched_count: int | None = None
    # Horizontal scroll of the chip row (clamped to chip_scroll_max).
    chip_scroll_x: float = 0.0
    # Chip-row overflow; zero while the chips fit the band.
    chip_scroll_max: float = 0.0
    # Band of the chip row (x, y, w, h); None while the row is hidden.
    chip_band: Rect | None = None
    # Editor viewport rect in tree space, refreshed by the overlay each frame.
    view_rect: Rect | None = None
    dragging_width: float | None = None
    width_clamped: bool = False
    scroll: float = 0.0
    scroll_max: float = 0.0
    h_scroll: float = 0.0
    h_scroll_max: float = 0.0
    # Follow Active tracking: last revealed active node and one with a pending reveal.
    followed_active: str | None = None
    follow_pending: str | None = None
    row_height: float = 16.0
    # True while the cursor sits over the type-list rows, so the zone outline
    # can light up on its own instead of following the whole panel. Hovering
    # the toolbar or the filter chips above the rows leaves it False.
    hovered_list_zone: bool = False
    # True while a list gesture is running that the cursor can drag out of the
    # zone mid-way (the middle-drag row scroll, the marquee drag), so the outline
    # stays lit until the gesture ends. The scrollbar and width drags carry their
    # own flags above and are not repeated here.
    list_gesture_active: bool = False
    # Marquee drag over the rows: True once the cursor travelled far enough to
    # draw a box, with its two corners in region pixels. Cleared on release.
    marquee_active: bool = False
    marquee_start: tuple[int, int] | None = None
    marquee_end: tuple[int, int] | None = None
    hovered_type_label: str | None = None
    hovered_list_row: tuple[str, str] | None = None
    scrollbar: ScrollbarState = field(default_factory=ScrollbarState)
    h_scrollbar: ScrollbarState = field(default_factory=ScrollbarState)
    expanded: set[str] = field(default_factory=set)
    row_rects: list[RowHit] = field(default_factory=list)
    node_rects: list[NodeRowHit] = field(default_factory=list)
    toggle_rects: dict[str, Rect] = field(default_factory=dict)
    list_zone_rect: Rect | None = None
    # Row viewport of the type list (excludes toolbar and chips).
    list_view_rect: Rect | None = None
    visible_row_keys: list[tuple] = field(default_factory=list)
    visible_row_index_map: dict[tuple, int] = field(default_factory=dict)
    arrow_key: tuple | None = None
    anim_active: bool = False
    anim_from: float = 0.0
    anim_target: float = -1.0
    anim_start: float = 0.0
    anim_duration: float = 0.33
    anim_timer: Any = None


@dataclass
class SharedTreeCache:
    """Cache compiled tree data and its compile schedule, shared per node tree.

    All areas showing the same node tree share one compile, one fingerprint,
    and one pending settle timer. GPU batches stay per-area, because culling,
    scale, and hover state differ between minimaps.
    """

    fingerprint: Any = None
    tree_data: dict | None = None
    tree_version: int = 0
    position_version: int = 0
    # Generation split (Phase 2.2): geometry_version tracks everything the wire
    # batches consume (positions, link endpoints, structure); style_version
    # tracks display-only changes (selection, colors, mute/hide, labels) that
    # must rebuild rects, wire highlights, and markers without re-tessellating
    # the regular wires.
    geometry_version: int = 0
    style_version: int = 0
    # Signature of the compiled wire endpoints. The compile measures this after
    # every full recompile to decide the geometry bump, because a fingerprint
    # slot cannot see every geometry edit (socket visibility, node collapse).
    wire_signature: int = 0
    tree_ptr: int | None = None
    pending_timer: Any = None
    pending_timer_deadline: float = 0.0
    pending_fingerprint: Any = None
    pending_flush: Callable[[], None] | None = None
    pending_immediate: bool = False
    pending_settle_flush: bool = False
    force_immediate: bool = False
    # True while a node gesture (box select, move, link) holds the snapshot.
    # The transition back to False invalidates the frozen read.
    gesture_active: bool = False
    # Cached snapshot result, so a redraw that follows no file change does not
    # re-read the tree. The dirty flag is set by a depsgraph handler; the
    # fallback window bounds how long a missed change can go unnoticed.
    snapshot: tuple | None = None
    snapshot_key: tuple | None = None
    snapshot_dirty: bool = True
    snapshot_ts: float = 0.0


@dataclass
class RebuildStats:
    """Count and time batch rebuilds, by trigger reason.

    Diagnostics only. The draw path counts a rebuild whenever a trigger fires
    and times the work that rebuild does, so a slow frame can be attributed to
    a trigger instead of inferred from the stage totals. A cached frame returns
    long before any of this runs, so the steady path pays nothing.

    Count tags: ``key``, ``rect``, ``scale``, ``drift``, ``wire_drift``, and
    ``initial`` are the content-bake triggers (one rebuild can carry several);
    ``content`` counts one content rebake, ``wires`` and ``markers`` the two
    wire-side rebuilds, and ``invalidate`` an explicit cache reset.
    """

    counts: dict[str, int] = field(default_factory=dict)
    microseconds: dict[str, float] = field(default_factory=dict)

    def record(self, *tags: str) -> None:
        """Count one rebuild under each of its *tags*."""
        for tag in tags:
            self.counts[tag] = self.counts.get(tag, 0) + 1

    def record_time(self, stage: str, seconds: float) -> None:
        """Add *seconds* of rebuild work to the running total for *stage*."""
        self.microseconds[stage] = self.microseconds.get(stage, 0.0) + seconds * 1e6

    def reset(self) -> None:
        """Drop every count and duration."""
        self.counts.clear()
        self.microseconds.clear()

    def tally(self) -> dict[str, Any]:
        """Return a JSON-ready snapshot: rebuild counts and per-stage milliseconds."""
        return {
            "counts": dict(sorted(self.counts.items())),
            "ms": {stage: round(value / 1000.0, 3) for stage, value in sorted(self.microseconds.items())},
        }

    def summary(self) -> str:
        """Return a one-line summary of the tally for the debug log."""
        counts = ", ".join(f"{tag}={count}" for tag, count in sorted(self.counts.items()))
        times = ", ".join(f"{stage}={value / 1000.0:.1f}ms" for stage, value in sorted(self.microseconds.items()))
        parts = [part for part in (counts, times) if part]
        return "; ".join(parts) if parts else "no rebuilds"


@dataclass
class RenderCache:
    """Cache per-area GPU batches and type-list layout state."""

    backdrops_batch: Any = None
    borders_batch: Any = None
    frames_fill_batch: Any = None
    frames_border_batch: Any = None
    zone_fills_batch: Any = None
    node_labels: list[tuple[int, str, float, float, tuple[float, ...], float]] | None = None
    # Node names kept bright by the active search/chip filter, recorded at bake
    # time. The dynamic hover highlight skips nodes outside it, mirroring the
    # baked highlight's old filtered-out check.
    filter_names: frozenset[str] | None = None
    wire_batches: list | None = None
    wire_highlight_batch: Any = None
    marker_batch: Any = None
    socket_batch: Any = None
    reroute_batch: Any = None
    list_key: Any = None
    list_entries: list | None = None
    list_layout: dict | None = None
    list_children: dict = field(default_factory=dict)
    list_filtered_children: dict = field(default_factory=dict)
    list_effective_expanded: set = field(default_factory=set)
    list_swatches_batch: Any = None
    list_swatches_border_batch: Any = None
    list_chevrons: tuple = ()
    batch_key: Any = None
    batch_scale: float = 1.0
    batch_anchor: Vec2 = (0.0, 0.0)
    # Cull window signature the current bake was cut against:
    # (map_x - anchor_x + pan_x, map_y - anchor_y + pan_y, map_w, map_h).
    # It carries the window's extent and the insets it reserves, and nothing
    # else — the panel's screen position cancels out, because the content matrix
    # places the bake at the anchor. A different signature (type-list toggle,
    # panel resize) invalidates the bake like a key change; a panel drag does
    # not.
    batch_cull: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    wire_key: Any = None
    wire_scale: float = 1.0
    # View state at the last wire tessellation. Wire batches are culled
    # against the cull window, so view drift is measured from here rather
    # than from batch_anchor (which updates on every rebuild). wire_unculled
    # is True when the whole tree fit inside the window at bake time: every
    # wire is present, so drift cannot expose a missing wire and the drift
    # trigger may be skipped until the next re-tessellation.
    wire_anchor: Vec2 = (0.0, 0.0)
    wire_unculled: bool = False
    # Gate for the marker + wire-highlight batches (style generation plus the
    # same wire parameters; markers also depend on show_borders).
    style_key: Any = None
    style_scale: float = 1.0
    last_seen_scale: float = 0.0
    # Monotonic timestamp in milliseconds of the last scale change.
    scale_last_change_ts: float = 0.0
    # Rebuild tally for the debug log and the benchmark; not a batch field, so
    # an invalidation keeps the history it is supposed to explain.
    rebuild_stats: RebuildStats = field(default_factory=RebuildStats)
    _batches_dirty: bool = False

    # Field categories for declarative invalidation, split by what a rebuild
    # costs. The wire batches are the only O(links) group: everything else is a
    # per-node or per-list rebuild, so a change that cannot move wire geometry
    # leaves them baked.
    _RECT_FIELDS = (
        "backdrops_batch",
        "borders_batch",
        "frames_fill_batch",
        "frames_border_batch",
        "zone_fills_batch",
        "node_labels",
        "socket_batch",
        "reroute_batch",
        "batch_key",
        "batch_cull",
    )
    _STYLE_FIELDS = ("wire_highlight_batch", "marker_batch", "style_key")
    _WIRE_FIELDS = ("wire_batches", "wire_key")
    _LIST_FIELDS = (
        "list_key",
        "list_entries",
        "list_layout",
        "list_children",
        "list_filtered_children",
        "list_swatches_batch",
        "list_swatches_border_batch",
        "list_chevrons",
        "list_effective_expanded",
    )
    _BATCH_FIELDS = _RECT_FIELDS + _STYLE_FIELDS + _WIRE_FIELDS + _LIST_FIELDS

    def _reset_fields(self, field_names: tuple[str, ...]) -> None:
        """Reset the given fields to their default values."""
        defaults = {
            f.name: f.default_factory() if f.default_factory is not MISSING else f.default
            for f in self.__dataclass_fields__.values()
        }
        for name in field_names:
            setattr(self, name, defaults[name])

    def invalidate_content_batches(self) -> None:
        """Clear the content, style, and list batches but keep the wire batches.

        Use for settings and gestures that repaint content without changing wire
        geometry. Nothing is left stale behind: a changed cull window still
        re-tessellates the wires on the next bake, because the bake was cut
        against a different window.
        """
        self.rebuild_stats.record("invalidate")
        self._reset_fields(self._RECT_FIELDS + self._STYLE_FIELDS + self._LIST_FIELDS)

    def invalidate_wire_batches(self) -> None:
        """Clear the wire batches only, for curvature, thickness, or color changes."""
        self.rebuild_stats.record("invalidate")
        self._reset_fields(self._WIRE_FIELDS)

    def invalidate_batches_only(self) -> None:
        """Clear every GPU batch and layout cache for display-only preference changes.

        Use when a setting affects rendering but not what tree data must be
        compiled, or when the affected group is unknown; the shared tree data and
        fingerprints are untouched. Prefer :meth:`invalidate_content_batches`
        when wire geometry cannot change — the wire batches are the expensive
        ones to rebuild.
        """
        self.rebuild_stats.record("invalidate")
        self._reset_fields(self._BATCH_FIELDS)


@dataclass
class MinimapState:
    """Store per-area minimap state combining view, interaction, and cache."""

    enabled: bool = True
    view: ViewState = field(default_factory=ViewState)
    interaction: InteractionState = field(default_factory=InteractionState)
    list: ListState = field(default_factory=ListState)
    cache: RenderCache = field(default_factory=RenderCache)
    buttons: ButtonState = field(default_factory=ButtonState)
    last_tree_ptr: int | None = None
    # Framing saved per node tree: the framed world rect and whether that rect is
    # a whole-tree frame, so a revisit re-fits against that tree's bounds.
    tree_views: dict[int, tuple[Rect, bool]] = field(default_factory=dict)
    shared: SharedTreeCache | None = None

    def tree_data(self) -> dict | None:
        """Return the compiled tree data shared by this area's node tree."""
        shared = self.shared
        return shared.tree_data if shared is not None else None

    def request_immediate_compile(self) -> None:
        """Flag the shared tree cache so the next draw re-reads and compiles at once.

        Selection changes never tag the depsgraph, so the snapshot dirty flag
        has to be raised here too: without it the next draw reuses the cached
        snapshot, the fingerprint looks unchanged, and the compile is skipped.
        The flag is consumed by the snapshot read, so it costs one tree walk.
        """
        shared = self.shared
        if shared is not None:
            shared.force_immediate = True
            shared.snapshot_dirty = True


_minimap_state: dict[int, MinimapState] = {}
_minimap_window_operators: dict[int, Operator] = {}
_snapshot_refresh_timer: Any = None
_shared_tree_caches: dict[int, SharedTreeCache] = {}
_registration_state: dict[str, bool] = {"done": False}
# Seconds between periodic stale-area/tree prunes on the refresh timer. Long
# enough to keep the walk off the redraw path, short enough to bound the window
# in which a recycled area pointer could inherit an old state.
_AREA_CLEANUP_INTERVAL: float = 5.0
_last_area_cleanup: float = 0.0


def _shared_tree_cache(tree_ptr: int) -> SharedTreeCache:
    """Return the shared compile cache for a node tree pointer, creating it if needed."""
    shared = _shared_tree_caches.get(tree_ptr)
    if shared is None:
        shared = SharedTreeCache(tree_ptr=tree_ptr)
        _shared_tree_caches[tree_ptr] = shared
    return shared


# Node gestures that stay modal for the whole interaction: moving, adding,
# linking, resizing, and box-selecting nodes. Only Blender's own node and
# transform operators count; Nodemap's persistent navigate operator and
# third-party modals must not hold the minimap's update open.
_BLOCKING_MODAL_PREFIXES: tuple[str, ...] = ("NODE_OT_", "TRANSFORM_OT_")


def _blocking_modal_active() -> bool:
    """Return True while a node edit gesture runs in a modal operator."""
    window = bpy.context.window
    if window is None:
        return False
    try:
        operators = window.modal_operators
    except AttributeError:
        # Older Blender builds do not expose the running modals; fall back to
        # the plain debounce behaviour.
        return False
    for operator in operators:
        if operator is None:
            # A modal whose operator type was unregistered (add-on reload)
            # resolves to None; it cannot be a node gesture.
            continue
        try:
            idname = operator.bl_idname
        except (AttributeError, ReferenceError):
            continue
        if idname and idname.startswith(_BLOCKING_MODAL_PREFIXES):
            return True
    return False


def _unregister_pending_timer(shared: SharedTreeCache) -> None:
    """Unregister the shared cache's pending settle timer, if any."""
    if shared.pending_timer is None:
        return
    try:
        bpy.app.timers.unregister(shared.pending_timer)
    except (ValueError, RuntimeError):
        pass
    shared.pending_timer = None
    shared.pending_flush = None
    shared.pending_timer_deadline = 0.0


def _schedule_settle(
    shared: SharedTreeCache,
    flush: Callable[[], None],
    delay: float,
    immediate: bool = False,
) -> None:
    """Arm the shared settle timer, replacing any pending schedule.

    *flush* performs the actual compile. While a blocking modal operator runs,
    the timer holds and re-checks on ``INTERACTION_POLL_SECS`` instead of
    firing, so no compile lands on the drag path. Once the gesture ends the
    flush reads the final tree state exactly once.
    """
    _unregister_pending_timer(shared)
    shared.pending_flush = flush
    interval = 0.0 if immediate else delay

    def _settle_tick():
        if _blocking_modal_active():
            return INTERACTION_POLL_SECS
        if shared.gesture_active:
            # The gesture ended before a draw could notice. Its selection
            # edits never tag the depsgraph, so the snapshot frozen for the
            # gesture is stale; re-read it before this flush compiles.
            shared.gesture_active = False
            shared.snapshot_dirty = True
        shared.pending_timer = None
        shared.pending_flush = None
        flush()
        return None

    bpy.app.timers.register(_settle_tick, first_interval=interval)
    shared.pending_timer = _settle_tick
    shared.pending_timer_deadline = time.perf_counter() + delay


def _cleanup_shared_tree_caches() -> None:
    """Unregister pending settle timers and drop all shared tree caches (unload)."""
    for shared in _shared_tree_caches.values():
        _unregister_pending_timer(shared)
    _shared_tree_caches.clear()


@persistent
def _mark_snapshots_dirty(scene, depsgraph) -> None:
    """Flag every shared tree cache so its next draw re-reads the node tree.

    Node edits (positions, labels, colors, links) all tag the depsgraph, so one
    handler covers the whole set instead of subscribing to each property.
    Persistent so a file load does not drop it before it can run.
    """
    for shared in _shared_tree_caches.values():
        shared.snapshot_dirty = True


def _register_snapshot_dirty_handler() -> None:
    """Append the snapshot dirty handler to the depsgraph update list."""
    handlers = bpy.app.handlers.depsgraph_update_post
    if _mark_snapshots_dirty not in handlers:
        handlers.append(_mark_snapshots_dirty)


def _unregister_snapshot_dirty_handler() -> None:
    """Remove the snapshot dirty handler (unload)."""
    handlers = bpy.app.handlers.depsgraph_update_post
    if _mark_snapshots_dirty in handlers:
        handlers.remove(_mark_snapshots_dirty)


def _minimap_refresh_tick() -> float | None:
    """Redraw the areas whose cached tree snapshot has aged past the fallback window.

    The snapshot cache is only re-read from a draw, so an edit the depsgraph
    never announces would leave the minimap frozen on its last frame until some
    unrelated event tags a redraw. Redrawing the aged areas bounds that lag to
    the fallback window instead of leaving it open-ended.
    """
    global _last_area_cleanup
    now = time.perf_counter()
    if now - _last_area_cleanup >= _AREA_CLEANUP_INTERVAL:
        _last_area_cleanup = now
        _cleanup_area_states()
    for area_ptr, state in _minimap_state.items():
        shared = state.shared
        if not state.enabled or shared is None or shared.snapshot is None:
            continue
        if now - shared.snapshot_ts >= SNAPSHOT_FALLBACK_SECS:
            redraw_ui("NODE_EDITOR", area_ptr, log=False)
    return SNAPSHOT_REFRESH_INTERVAL


def _register_snapshot_refresh_timer() -> None:
    """Start the repeating snapshot refresh timer, replacing any earlier one."""
    global _snapshot_refresh_timer
    _unregister_snapshot_refresh_timer()
    try:
        bpy.app.timers.register(_minimap_refresh_tick, first_interval=SNAPSHOT_REFRESH_INTERVAL)
        _snapshot_refresh_timer = _minimap_refresh_tick
    except (RuntimeError, ValueError):
        _snapshot_refresh_timer = None


def _unregister_snapshot_refresh_timer() -> None:
    """Stop the snapshot refresh timer (unload)."""
    global _snapshot_refresh_timer
    if _snapshot_refresh_timer is None:
        return
    try:
        bpy.app.timers.unregister(_snapshot_refresh_timer)
    except (ValueError, RuntimeError):
        pass
    _snapshot_refresh_timer = None


def _cancel_button_hide_timer(state: MinimapState) -> None:
    """Unregister the pending button auto-hide timer for *state*, if any."""
    timer = state.buttons.hide_timer
    if timer is None:
        return
    try:
        bpy.app.timers.unregister(timer)
    except (ValueError, RuntimeError):
        pass
    state.buttons.hide_timer = None


def _schedule_button_hide(state: MinimapState, area_ptr: int | None, delay: float) -> None:
    """Register a one-shot timer that auto-hides the minimap buttons after *delay*.

    The delay keeps the chrome from flickering away the moment the pointer
    leaves the minimap.
    """
    if state.buttons.hide_timer is not None:
        return

    def _fire() -> None:
        state.buttons.hide_timer = None
        if not state.buttons.auto_hidden:
            state.buttons.auto_hidden = True
            redraw_ui("NODE_EDITOR", area_ptr)

    try:
        bpy.app.timers.register(_fire, first_interval=max(delay, 0.0))
        state.buttons.hide_timer = _fire
    except (RuntimeError, ValueError):
        state.buttons.hide_timer = None


def _cleanup_button_hide_timers() -> None:
    """Unregister every pending button auto-hide timer (called on unload)."""
    for state in _minimap_state.values():
        _cancel_button_hide_timer(state)


def _cancel_list_anim_timer(state: MinimapState) -> None:
    """Unregister the pending list-animation redraw timer for *state*, if any."""
    timer = state.list.anim_timer
    if timer is None:
        return
    try:
        bpy.app.timers.unregister(timer)
    except (ValueError, RuntimeError):
        pass
    state.list.anim_timer = None


def _cleanup_list_anim_timers() -> None:
    """Unregister every pending list-animation timer (called on unload)."""
    for state in _minimap_state.values():
        _cancel_list_anim_timer(state)


def _state(area_ptr: int | None = None) -> MinimapState:
    """Return the minimap state for the given area, initializing defaults if needed."""
    if area_ptr is None:
        try:
            area_ptr = bpy.context.area.as_pointer()
        except (AttributeError, ReferenceError):
            return MinimapState()
    if area_ptr not in _minimap_state:
        state = MinimapState()
        try:
            prefs = get_addon_preferences()
            if prefs:
                state.enabled = prefs.settings.show_by_default
        except (AttributeError, ReferenceError):
            pass
        _minimap_state[area_ptr] = state
    return _minimap_state[area_ptr]


def _toggle_list_chip(state: MinimapState, chip_id: str) -> None:
    """Toggle a quick-filter chip on the node list and reset its scroll."""
    if chip_id in state.list.chips:
        state.list.chips.discard(chip_id)
    else:
        state.list.chips.add(chip_id)
    state.list.scroll = 0.0
    state.list.h_scroll = 0.0
    state.cache.list_key = None


def _cleanup_area_states() -> None:
    """Remove stale entries from `_minimap_state` and `_shared_tree_caches`."""
    screens = getattr(bpy.data, "screens", None)
    if screens is None:
        # bpy.data is a restricted proxy while add-ons register, so no data-block
        # may be read yet. The refresh timer retries once registration completes.
        return
    active_area_pointers: set[int] = set()
    live_tree_pointers: set[int] = set()
    # Walk every screen, not just each window's active one, so areas and trees in
    # inactive workspaces keep their state and are not mistaken for dead pointers.
    for screen in screens:
        for area in screen.areas:
            if area.type != "NODE_EDITOR":
                continue
            active_area_pointers.add(area.as_pointer())
            space = area.spaces.active if area.spaces else None
            tree = getattr(space, "edit_tree", None) if space is not None else None
            if tree is not None:
                try:
                    live_tree_pointers.add(tree.as_pointer())
                except ReferenceError:
                    pass
    stale_pointers = [area_ptr for area_ptr in _minimap_state if area_ptr not in active_area_pointers]
    for area_ptr in stale_pointers:
        state = _minimap_state[area_ptr]
        _cancel_button_hide_timer(state)
        _cancel_list_anim_timer(state)
        del _minimap_state[area_ptr]
    if stale_pointers:
        logger.debug("_cleanup_area_states: removed %d stale entries", len(stale_pointers))
    stale_tree_pointers = [tree_ptr for tree_ptr in _shared_tree_caches if tree_ptr not in live_tree_pointers]
    for tree_ptr in stale_tree_pointers:
        _unregister_pending_timer(_shared_tree_caches[tree_ptr])
        del _shared_tree_caches[tree_ptr]
    if stale_tree_pointers:
        logger.debug("_cleanup_area_states: removed %d stale tree caches", len(stale_tree_pointers))


def _reset_list_state(list_state: ListState) -> None:
    """Clear the type list's search, chips, expansion, scroll, and animation state.

    Every one of these names nodes of the tree the list was built for, so they
    cannot survive a change of node tree.
    """
    list_state.anim_active = False
    list_state.anim_target = -1.0
    list_state.search_query = ""
    list_state.search_cursor = 0
    list_state.chips.clear()
    list_state.chip_rects.clear()
    list_state.hovered_chip = None
    list_state.expanded.clear()
    list_state.scroll = 0.0
    list_state.h_scroll = 0.0
    list_state.followed_active = None
    list_state.follow_pending = None
    list_state.matched_count = None
    list_state.hovered_type_label = None
    list_state.hovered_list_row = None
    list_state.row_rects.clear()
    list_state.node_rects.clear()
    list_state.toggle_rects.clear()
    list_state.visible_row_keys.clear()
    list_state.visible_row_index_map.clear()


def _reset_area_state_for_new_file(state: MinimapState) -> None:
    """Reset one area's minimap state after a .blend file was loaded.

    The compiled tree data, the GPU batches, and the saved per-tree framing all
    belong to data-blocks the load just freed, so they are dropped and the view
    is left to re-frame the new tree from scratch. The ``enabled`` flag and the
    area's own identity survive: the area itself is still there.
    """
    _cancel_button_hide_timer(state)
    _cancel_list_anim_timer(state)
    state.shared = None
    state.cache.invalidate_batches_only()
    # Fields _BATCH_FIELDS does not cover: the bake generations and anchors the
    # next bake compares against, plus the filter set the hover highlight reads.
    state.cache.filter_names = None
    state.cache.batch_scale = 0.0
    state.cache.batch_anchor = (0.0, 0.0)
    state.cache.batch_cull = (0.0, 0.0, 0.0, 0.0)
    state.cache.wire_scale = 1.0
    state.cache.wire_anchor = (0.0, 0.0)
    state.cache.wire_unculled = False
    state.cache.style_scale = 1.0
    state.cache.scale_last_change_ts = 0.0
    state.last_tree_ptr = None
    state.tree_views.clear()
    state.view = ViewState()
    state.interaction = InteractionState()
    _reset_list_state(state.list)
    state.buttons.hovered_button_id = None
    state.buttons.pressed_button_id = None
    state.buttons.auto_hidden = False


def _clear_file_loaded_state() -> None:
    """Drop every cache built from the previous file (called from load_post).

    Loading a .blend frees all of its data-blocks. The shared caches are keyed
    by tree pointer and a freed pointer can be handed to the new file's tree,
    so keeping them would draw the previous file's compile against the new
    tree. Pending settle timers and the per-area GPU batches go with them.
    """
    for shared in _shared_tree_caches.values():
        _unregister_pending_timer(shared)
    _shared_tree_caches.clear()
    for state in _minimap_state.values():
        _reset_area_state_for_new_file(state)
    logger.debug("file load: cleared shared tree caches and area batches")


@persistent
def _on_file_loaded(*_args) -> None:
    """Clear the caches after a .blend file loads.

    Marked persistent so Blender keeps the handler through the load that calls
    it; a plain handler is dropped before it ever runs.
    """
    _clear_file_loaded_state()


def _register_file_loaded_handler() -> None:
    """Append the file-load cleanup handler to load_post."""
    handlers = bpy.app.handlers.load_post
    if _on_file_loaded not in handlers:
        handlers.append(_on_file_loaded)


def _unregister_file_loaded_handler() -> None:
    """Remove the file-load cleanup handler (unload)."""
    handlers = bpy.app.handlers.load_post
    if _on_file_loaded in handlers:
        handlers.remove(_on_file_loaded)


def _ensure_area_states() -> None:
    """Pre-populate state for all existing NODE_EDITOR areas (called at registration)."""
    _cleanup_area_states()
    window_manager = bpy.context.window_manager
    if not window_manager:
        logger.debug("_ensure_area_states: no window_manager")
        return
    count = 0
    for window in window_manager.windows:
        if not window or not window.screen:
            continue
        for area in window.screen.areas:
            if area.type == "NODE_EDITOR":
                area_ptr = area.as_pointer()
                _state(area_ptr)
                count += 1
                window_name = window.screen.name if window.screen else "?"
                logger.debug("_ensure_area_states: created state for area %d (window %s)", area_ptr, window_name)
    logger.debug("_ensure_area_states: %d NODE_EDITOR areas processed", count)
