"""Shared numeric and string constants for the nodemap extension."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Minimap geometry
# ---------------------------------------------------------------------------
MIN_MAP_WIDTH: int = 160
MIN_MAP_HEIGHT: int = 100
# The panel's outer corner radius, as a factor of the theme's panel roundness.
# Every fill that covers the whole panel rect uses it, so the backdrop and the
# chrome zones share one silhouette: a chrome fill at the bare radius cuts
# tighter corners than the panel behind it, which shows once the chrome has a
# color of its own.
PANEL_RADIUS_SCALE: float = 1.1
# Minimum height while the type list sits on top and is open. The strip needs
# room for its toolbar and at least one row above the reserved minimap area;
# a shorter panel would push the list chrome into the buttons below. The chip
# row hides before this limit is reached.
MIN_MAP_HEIGHT_TOP_LIST: int = 150

# ---------------------------------------------------------------------------
# Interaction handles
# ---------------------------------------------------------------------------
# Grab width of the resize hit areas. Visual only for hit-testing; the gap
# between the minimap frame and its content is CONTENT_PADDING below.
HANDLE_THICKNESS: int = 5

# Half-width of the grab band for resizing the type-list height when the
# list sits on top; the band centers on the strip's bottom edge.
LIST_TOP_RESIZE_HALF_WIDTH: int = 5

# ---------------------------------------------------------------------------
# Content padding
# ---------------------------------------------------------------------------
# Single knob for the gap between the minimap frame and its content (node
# area, type-list zone, edge pills). Scrollbars keep their own
# SCROLLBAR_INSET/SCROLLBAR_THICKNESS metrics. Spacing between the elements
# themselves uses ELEMENT_GAP below.
CONTENT_PADDING: int = 4

# ---------------------------------------------------------------------------
# Element gap
# ---------------------------------------------------------------------------
# Single knob for the space between UI elements (search bar to type list,
# type list to button row). Offsets from the exterior border stay on
# CONTENT_PADDING above.
ELEMENT_GAP: int = 3

# Width of the divider between the type list and the rest of the minimap. It
# is wider than ELEMENT_GAP so the strip reads as separate from the map and
# leaves a comfortable band to grab for resizing the list. The left placement
# separates the zone from the node area; the top placement separates the strip
# from the button row beneath it.
LIST_MAP_GAP: int = 6

# Single knob for the gap between the minimap and the editor region edges.
# Breadcrumb and asset-shelf offsets derive from this plus their fixed heights.
MINIMAP_MARGIN: int = 12

# Heights of the editor rows the minimap must clear: the breadcrumb context
# path and the compositor asset shelf.
CONTEXT_PATH_HEIGHT: int = 29
ASSET_SHELF_HEIGHT: int = 24

# ---------------------------------------------------------------------------
# Dock / snap-to-border
# ---------------------------------------------------------------------------
MAP_SNAP_TOLERANCE: float = 8.0
DOCK_DWELL_MS: float = 180.0

# Corners snap from farther away than plain edges so they win whenever the map
# is near one. The centered edge docks are narrow: the map center must sit
# within this percentage of the safe axis span from the border's midpoint.
MAP_CORNER_SNAP_RADIUS: float = 20.0
MAP_SNAP_CENTER_ZONE_PCT: float = 10.0

# Position categories for the free-drag / docked minimap.
CORNER_POSITIONS: frozenset[str] = frozenset({"TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"})
BORDER_POSITIONS: frozenset[str] = frozenset({"TOP_BORDER", "BOTTOM_BORDER", "LEFT_BORDER", "RIGHT_BORDER"})

# ---------------------------------------------------------------------------
# Framing / zoom
# ---------------------------------------------------------------------------
# Editor marquee/selection framing treats MAX_FRAME_ZOOM as an absolute
# pixels-per-unit cap; minimap zoom uses MAX_MAP_SCALE/MIN_MAP_SCALE below.
MAX_FRAME_ZOOM: float = 20.0
EDITOR_FIT_MARGIN: float = 0.15

# Absolute minimap zoom limits in pixels per tree unit, anchored to a
# default-width (140-unit) node so the usable range does not depend on tree
# size: at the max a node measures 280px, at the min about 3px.
MAX_MAP_SCALE: float = 2.0
MIN_MAP_SCALE: float = 0.02

# Zoom-out floor as a fraction of the frame-all fit. Very large trees fit
# below MIN_MAP_SCALE, where the absolute floor would pin the view at zoom 1.0
# and block zooming out entirely; this always leaves a margin around the
# bounds instead.
MIN_MAP_FIT_ZOOM_OUT: float = 0.25

# Margin the drawn editor viewport indicator keeps inside the content outline.
# Framing fits its target inset by this much, and Follow View fits and clamps
# the indicator against the same inset box, so it never lands on the border.
VIEW_INDICATOR_INSET_PX: float = 1.0

# Wheel zoom steps the view by this factor per notch.
WHEEL_ZOOM_IN: float = 1.15
WHEEL_ZOOM_OUT: float = 0.85

# Zoom buttons take a larger step than the wheel: one click zooms in by half,
# the other undoes it, so a pair of clicks returns to the starting zoom.
BUTTON_ZOOM_IN: float = 1.5
BUTTON_ZOOM_OUT: float = 1.0 / BUTTON_ZOOM_IN

# ---------------------------------------------------------------------------
# Node labels
# ---------------------------------------------------------------------------
LABEL_MARGIN_PX: float = 12.0

# ---------------------------------------------------------------------------
# Text outline
# ---------------------------------------------------------------------------
# blf.shadow level 6 is FontShadowType::Outline, a 1px dilation of the glyph alpha.
BLF_SHADOW_OUTLINE: int = 6
TEXT_OUTLINE_ALPHA: float = 0.8
TEXT_OUTLINE_LUMINANCE_THRESHOLD: float = 0.4

# Rec. 709 luminance weights used to pick a contrasting outline color.
TEXT_LUMINANCE_R: float = 0.2126
TEXT_LUMINANCE_G: float = 0.7152
TEXT_LUMINANCE_B: float = 0.0722

# ---------------------------------------------------------------------------
# UI text shadow
# ---------------------------------------------------------------------------
# Blender 5.4 exposes the UI text shadow through the theme; older versions
# hardcode it in the built-in font styles, so those values are the fallback.
# The widget style uses an internal 1px dilation that blf.shadow rejects (it
# only accepts 0, 3, 5, 6), so the small blur stands in for it; the alpha and
# offset match the outliner's item text.
TEXT_SHADOW_NONE: int = 0
TEXT_SHADOW_TYPE_FALLBACK: int = 3
TEXT_SHADOW_OFFSET_FALLBACK: tuple[int, int] = (0, -1)
TEXT_SHADOW_COLOR_FALLBACK: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.5)

# ---------------------------------------------------------------------------
# Type-list zone
# ---------------------------------------------------------------------------
TYPE_LIST_FONT_ID: int = 0
TYPE_LIST_FONT_SIZE: int = 11
TYPE_LIST_MIN_WIDTH: float = 72.0
LIST_PAD_X: float = 6.0
LIST_SWATCH: float = 10.0
LIST_SWATCH_GAP: float = 5.0
LIST_COUNT_GAP: float = 4.0
SCROLLBAR_HIT_PAD: float = 6.0
TYPE_LIST_ANIM_DURATION: float = 0.08
EMPTY_FINGERPRINT: tuple = (0, 0.0, "", 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0, 0)

# Scrollbar appearance
SCROLLBAR_THICKNESS: float = 3.0
SCROLLBAR_THICKNESS_HOVER: float = 6.0
SCROLLBAR_INSET: float = 3
SCROLLBAR_MIN_THUMB: float = 9.0
SCROLLBAR_ALPHA: float = 0.2
# Cursor distance, in pixels, over which a scrollbar grows toward its hovered
# appearance before the cursor reaches its gutter.
SCROLLBAR_PROXIMITY_RADIUS: float = 20.0
# Steps the proximity factor is quantized to, so cursor travel within a step
# costs no redraw.
SCROLLBAR_PROXIMITY_STEPS: int = 8
# Tree-unit slack when deciding a scrollbar's extent already fits the camera.
SCROLLBAR_FIT_EPSILON: float = 1e-6
TYPE_LIST_ANIM_AWAIT_TIMEOUT: float = 1.0
TYPE_LIST_MIN_LABEL_W: float = 32.0
TYPE_LIST_ROW_HEIGHT_OFFSET: float = 8.0

# Cursor travel, in pixels, that turns a press over the type-list rows into a
# marquee drag. Anything below it stays a click on the row under the cursor.
LIST_MARQUEE_THRESHOLD: float = 3.0

# The type list moves from the left edge to the top edge once the minimap
# height exceeds width multiplied by this ratio (auto position only).
TYPE_LIST_ASPECT_THRESHOLD: float = 1.0

# Width limits of the search bar pill in the list-zone toolbar (pixels):
# the pill hides below the minimum width instead of collapsing, and clamps
# at the maximum width.
SEARCH_BAR_MIN_WIDTH: float = 64.0
SEARCH_BAR_MAX_WIDTH: float = 116.0
# Inset of the magnifier glyph from the search pill's left edge, and gap between
# the glyph and the query text, in ui_scale units. Mirrors Blender's own search
# field: its icon is inset by 4px, then the text sits 2px past the icon slot
# plus the 0.4 widget-unit text margin, which lands the glyph-to-text gap at 6px.
SEARCH_ICON_INSET: float = 4.0
SEARCH_ICON_GAP: float = 6.0

# Width of the outline strokes around the chrome elements (minimap panel, node
# content area, type-list panel and its selected rows, search pill, buttons and
# chips), in interface-scale units.
OUTLINE_WIDTH: float = 0.75

# Alpha factor the chrome outline drops to while the minimap has no focus. The
# outline reads at full strength under the cursor and recedes when the cursor is
# elsewhere, so the frame stops competing with the node content.
CHROME_OUTLINE_DIM: float = 0.4

# Drop shadow under the chrome elements (minimap panel, content outline, button
# row, filter chips, search pill, type list panel). The depth is in
# interface-scale units and the paint clip for that chrome has to carry it, or
# the scissor cuts the shadow away. The alpha is applied with the frame's master
# opacity at each draw site.
CHROME_SHADOW_DROP: int = 1
CHROME_SHADOW_COLOR: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.2)

# Quick-filter chip row metrics: fixed chip height (clear of the largest
# type-list font), horizontal text padding, and the gap between chips.
CHIP_HEIGHT: int = 18
CHIP_PAD_X: float = 6.0
CHIP_GAP: float = 3.0

# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------
# Smooth-drag, inertia, and frame/editor animations tick at this rate; the
# pan-speed preference then spreads them over a whole number of frames.
PAN_ANIM_FPS: float = 100.0
PAN_ANIM_INTERVAL: float = 1.0 / PAN_ANIM_FPS

# Fixed animation duration in frames for click-to-pan (fast snap).
PAN_FRAMES: float = 12.0

# Minimum animation duration in frames so close pans stay visible instead of
# collapsing to a single tick.
PAN_MIN_FRAMES: float = PAN_FRAMES * 0.75

# Inertia kicks in when a released drag ends above this velocity A view that has come to a stop
# under SMOOTH_DAMP_STILL sits still instead of wobbling.
INERTIA_MIN_SPEED: float = 2.0
SMOOTH_DAMP_STILL: float = 0.15

# Middle-mouse minimap pan uses a shorter glide than view pans: the release
# velocity is scaled down, needs a higher speed to trigger, and decays
# faster per tick.
INERTIA_PAN_VELOCITY_SCALE: float = 0.6
INERTIA_PAN_MIN_SPEED: float = 3.0
INERTIA_PAN_DECAY: float = 0.85

# ---------------------------------------------------------------------------
# Minimap chrome (header buttons, font)
# ---------------------------------------------------------------------------
FONT_SIZE: int = 11
BUTTON_SIZE: int = 20
# Drawn glyph extent for the 32px button icon PNGs, in ui_scale units.
BUTTON_ICON_SIZE: int = 16
# Extra breathing room between the buttons and the panel border while they float
# over the node area, that is with the button row reserve turned off. Without it
# the buttons hug the frame at the bare CONTENT_PADDING.
BUTTON_OVERLAY_GAP: int = 4

# Minimap area kept free of the type list: left placement reserves horizontal
# space, top placement reserves vertical space.
TYPE_LIST_RESERVE_LEFT: int = 5 * BUTTON_SIZE + 4 * CONTENT_PADDING - 1
TYPE_LIST_RESERVE_TOP: int = 4 * BUTTON_SIZE + 3 * CONTENT_PADDING - 1

# ---------------------------------------------------------------------------
# Tree snapshot
# ---------------------------------------------------------------------------
# The per-frame snapshot is skipped while nothing in the file has changed (a
# depsgraph update clears the dirty flag) and the display settings match. The
# periodic fallback re-reads the tree anyway, so a missed change event ages out
# instead of leaving the minimap stale for the rest of the session.
SNAPSHOT_FALLBACK_SECS: float = 0.5

# The snapshot is only re-read from a draw, so an edit the depsgraph never
# announces (a selection click, say) would leave the minimap frozen on its last
# frame until some unrelated event tags a redraw. This repeating tick redraws
# the areas whose snapshot has aged past the fallback window, so that lag stays
# bounded instead of open-ended.
SNAPSHOT_REFRESH_INTERVAL: float = 0.1

# A held update checks this often whether the edit gesture has ended. The poll
# only runs while a gesture is active, so the debounce resumes promptly without
# walking the node tree during the interaction.
INTERACTION_POLL_SECS: float = 0.05

# ---------------------------------------------------------------------------
# Batch building
# ---------------------------------------------------------------------------
MIN_SOCKET_SCALE: float = 0.1
SCALE_REBUILD_REL: float = 0.05
BATCH_DRIFT_PX: float = 384.0
CULL_MARGIN_PX: float = BATCH_DRIFT_PX + 32.0
# While the user is actively zooming, defer scale-bucket rebuilds and keep
# scaling the existing batches via the content matrix; rebuild once the scale
# holds still for ZOOM_SETTLE_MS. The ratio window bounds how far a deferred
# bake may drift before an immediate rebuild keeps culling/typography fresh.
ZOOM_SETTLE_MS: float = 180.0
ZOOM_DEFER_RATIO_MIN: float = 0.25
ZOOM_DEFER_RATIO_MAX: float = 0.75
# Group node marker strip thickness in tree units: the baked thickness
# scales with the zoom like node geometry, floored to stay visible.
GROUP_MARKER_THICKNESS: float = 10.0
# Gap between the node bottom and the marker strip in tree units, scaling
# with the zoom so the strip sits below the node instead of touching it.
GROUP_MARKER_GAP: float = 4.0

# ---------------------------------------------------------------------------
# Node rendering
# ---------------------------------------------------------------------------
NODE_ROUNDNESS_DEFAULT: float = 2.0
MUTE_ALPHA: float = 0.4

# ---------------------------------------------------------------------------
# Zone types
# ---------------------------------------------------------------------------
# Input -> output node bl_idname pairs that delimit a geometry-node zone body.
ZONE_INPUT_BL_IDNAMES: dict[str, str] = {
    "GeometryNodeSimulationInput": "GeometryNodeSimulationOutput",
    "GeometryNodeRepeatInput": "GeometryNodeRepeatOutput",
    "GeometryNodeForeachGeometryElementInput": "GeometryNodeForeachGeometryElementOutput",
    "NodeClosureInput": "NodeClosureOutput",
}

# Zone fill shape (in widget-unit multiples, matching Blender's node_draw.cc).
NODE_ZONE_PADDING: float = 1.0
ZONE_FILLET_RADIUS: float = 0.2
ZONE_FILLET_SEGMENTS: int = 5
ZONE_IO_TRIM: float = 0.75

# sRGB fallback values (Blender 5.3 default theme).
ZONE_THEME_DEFAULTS: dict[str, tuple[float, float, float, float]] = {
    "GeometryNodeSimulationInput": (0.400, 0.255, 0.384, 0.20),
    "GeometryNodeRepeatInput": (0.463, 0.318, 0.184, 0.20),
    "GeometryNodeForeachGeometryElementInput": (0.200, 0.322, 0.498, 0.20),
    "NodeClosureInput": (0.490, 0.490, 0.227, 0.20),
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
# Custom TRACE level, below DEBUG, for the add-on logger. Registered on
# ``logging`` by ``ui/preferences.py`` at import time. Lives here so the draw
# and compile layers can gate trace output without importing the UI package.
TRACE_LEVEL: int = 5
