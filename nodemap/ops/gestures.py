"""Provide the single gesture-owner model for minimap pointer interaction.

Each mouse button owns at most one gesture at a time — the Dear ImGui
``ActiveId`` and Blender ``HandleButtonState`` pattern: a press claims the
button's slot with a :class:`GestureTarget` describing what was hit, the
matching release dispatches on the target's kind, and nothing else about the
press is remembered. Buttons are independent, so a middle-drag can run
alongside a left press, the way the per-widget flags this model replaces
allowed. Because one slot per button holds only one gesture, a stale press
can never leak into a later release.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class GestureButton(StrEnum):
    """The mouse button a gesture is claimed for."""

    LEFT = "LEFT"
    RIGHT = "RIGHT"
    MIDDLE = "MIDDLE"


class GestureKind(StrEnum):
    """Classify what a press hit and how its release finishes."""

    # Frame button armed on press; the release activates it when the cursor is
    # still over the same button.
    BUTTON = "BUTTON"
    # Right button armed on a frame button; the release opens its context menu.
    CONTEXT_BUTTON = "CONTEXT_BUTTON"
    # Right button armed on the search zone; the release opens the list menu.
    CONTEXT_SEARCH = "CONTEXT_SEARCH"
    # Type-list header row: the right button selects the type's nodes on release
    # when the cursor is still over the row.
    LIST_ROW = "LIST_ROW"
    # Type-list child row: the right button selects its node on release when the
    # cursor is still over the row.
    LIST_CHILD = "LIST_CHILD"
    # Type-list expand toggle: the release expands or collapses the group.
    LIST_TOGGLE = "LIST_TOGGLE"
    # Type-list group-node double-click: the edit runs on press, the release
    # is consumed.
    LIST_GROUP_EDIT = "LIST_GROUP_EDIT"
    # Quick-filter chip: the release toggles it when the cursor is still over
    # the same chip.
    LIST_CHIP = "LIST_CHIP"
    # Search pill: the release focuses the box or moves the caret.
    LIST_SEARCH = "LIST_SEARCH"
    # Search clear button: the release clears the query.
    LIST_SEARCH_CLEAR = "LIST_SEARCH_CLEAR"
    # Type-list vertical scrollbar thumb drag.
    LIST_SCROLL = "LIST_SCROLL"
    # Type-list row viewport: the press anchors a drag box that selects the rows
    # it covers once the cursor passes the drag threshold, and stays a plain row
    # click below it.
    LIST_MARQUEE = "LIST_MARQUEE"
    # Type-list horizontal scrollbar thumb drag.
    LIST_H_SCROLL = "LIST_H_SCROLL"
    # Minimap vertical scrollbar thumb drag.
    MAP_SCROLL = "MAP_SCROLL"
    # Minimap horizontal scrollbar thumb drag.
    MAP_H_SCROLL = "MAP_H_SCROLL"
    # Minimap edge or corner resize drag.
    RESIZE = "RESIZE"
    # List/map divider drag; the list width follows the cursor.
    LIST_WIDTH = "LIST_WIDTH"
    # Move-grip drag of the whole minimap.
    MOVE = "MOVE"
    # Map-area gesture: pan, marquee, or plain click, resolved at press.
    MAP_PAN = "MAP_PAN"
    # Middle-drag map pan, handed to inertia on release.
    MMB_MAP_PAN = "MMB_MAP_PAN"
    # Middle-drag type-list scroll.
    MMB_LIST_SCROLL = "MMB_LIST_SCROLL"


@dataclass
class ScrollGrab:
    """Payload for a scrollbar-thumb drag: the pinned cursor offset in the thumb."""

    grab: float = 0.0


@dataclass
class ResizeGrab:
    """Payload for a resize-handle drag: the geometry the grab started from.

    ``start_values`` is the width/height pair in pixels; ``start_offset`` the
    FREE-mode offset the drag began with.
    """

    start_mouse: tuple[int, int] = (0, 0)
    start_values: tuple[int, int] = (0, 0)
    start_offset: tuple[int, int] = (0, 0)


@dataclass
class ListWidthGrab:
    """Payload for a list/map divider drag: the anchor and starting list size."""

    start_mouse: tuple[int, int] = (0, 0)
    start_px: int = 160


@dataclass
class MoveGrab:
    """Payload for the move-grip drag: the anchor plus the border-snap dwell.

    ``start_offset`` is the FREE offset the grip drag began with; the snap
    fields track how long the cursor has rested on a candidate dock.
    """

    start_mouse: tuple[int, int] = (0, 0)
    start_offset: tuple[int, int] = (0, 0)
    snap_candidate: tuple[float, float, str] | None = None
    snap_dwell: float = 0.0
    snap_last_time: float = 0.0


@dataclass
class ListMarqueeGrab:
    """Payload for a type-list marquee drag: its anchor and whether the box runs.

    The drag only tracks the box; the selection is applied once on release. The
    box stays a pending click until ``active`` flips past the drag threshold, so
    a click on a row never turns into an accidental drag selection.
    """

    start_mouse: tuple[int, int] = (0, 0)
    active: bool = False


@dataclass
class MiddleGrab:
    """Payload for a middle-drag pan or list scroll: the last cursor anchor."""

    start_mouse: tuple[int, int] = (0, 0)


@dataclass
class MapPanGrab:
    """Payload for the map-area gesture: pan, marquee, or plain click.

    One gesture covers the whole map interaction. The press resolves the
    modifiers into ``mode`` (the drag action) and ``click_action`` (the
    no-drag fallback); a PAN-mode press anchors ``drag_start`` and the drag
    begins once the cursor passes the click threshold (``dragging``). The
    FRAME_RECT modes run the marquee from the press instead. ``was_in_minimap``
    records that the press landed inside the panel, so a release outside
    cannot fire the click.
    """

    mode: str | None = None
    click_action: str | None = None
    click_extend: bool = False
    click_toggle: bool = False
    drag_start: tuple[int, int] | None = None
    dragging: bool = False
    was_in_minimap: bool = False


# Marquee drag modes of the map gesture: the marquee runs from the press, so
# there is no pan anchor and no click threshold.
_MARQUEE_MODES: frozenset[str] = frozenset({"FRAME_RECT", "FRAME_RECT_EDITOR"})

# Kinds that own a running drag: the cursor may travel outside the panel
# mid-gesture, so they keep the operator interactive and survive the
# cursor-left-the-editor cleanup that drops press-armed kinds.
_HELD_KINDS: frozenset[GestureKind] = frozenset(
    {
        GestureKind.LIST_MARQUEE,
        GestureKind.LIST_SCROLL,
        GestureKind.LIST_H_SCROLL,
        GestureKind.MAP_SCROLL,
        GestureKind.MAP_H_SCROLL,
        GestureKind.RESIZE,
        GestureKind.LIST_WIDTH,
        GestureKind.MOVE,
        GestureKind.MMB_MAP_PAN,
        GestureKind.MMB_LIST_SCROLL,
    }
)


@dataclass
class GestureTarget:
    """One claimed gesture: what the press hit and the drag state it carries.

    ``id`` carries the widget the press armed — a button, chip, or row label,
    or the :class:`~nodemap.core.state.ResizeHandle` of a resize grab.
    ``target`` carries the ``(label, node_name)`` pair of a list child or
    group row. ``payload`` carries the drag state for the kind: a
    :class:`ScrollGrab`, :class:`ResizeGrab`, :class:`ListWidthGrab`,
    :class:`MoveGrab`, :class:`MiddleGrab`, or :class:`MapPanGrab`.
    """

    kind: GestureKind
    button: GestureButton = GestureButton.LEFT
    id: str | None = None
    target: tuple[str, str] | None = None
    payload: Any = None

    @property
    def is_marquee(self) -> bool:
        """Return True for a map pan running its marquee drag."""
        return self.kind is GestureKind.MAP_PAN and self.payload.mode in _MARQUEE_MODES

    @property
    def is_held(self) -> bool:
        """Return True while the gesture owns a running drag.

        Held gestures keep the operator interactive while the cursor travels
        (it may drag outside the panel and back) and survive the
        cursor-left-the-editor cleanup. Every drag kind is held; the map pan
        is held once its drag started, its pan anchored, or its marquee is
        running — a plain click arming is not held, matching the flags this
        model replaces.
        """
        if self.kind is GestureKind.MAP_PAN:
            pan: MapPanGrab = self.payload
            return bool(pan.dragging or pan.drag_start is not None or pan.mode in _MARQUEE_MODES)
        return self.kind in _HELD_KINDS


class GestureTracker:
    """Track the one gesture each mouse button owns.

    A press claims its button's slot, replacing any earlier gesture for that
    button; the release clears it. Buttons are independent, so a middle-drag
    can run alongside a left press the way the per-widget flags used to allow.
    """

    def __init__(self) -> None:
        self._owners: dict[GestureButton, GestureTarget | None] = {button: None for button in GestureButton}

    def get(self, button: GestureButton) -> GestureTarget | None:
        """Return the gesture *button* owns, or None."""
        return self._owners[button]

    def set(self, gesture: GestureTarget) -> None:
        """Claim *gesture*'s button for *gesture*, replacing any earlier owner."""
        self._owners[gesture.button] = gesture

    def clear(self, button: GestureButton) -> GestureTarget | None:
        """Free *button*, returning the gesture it owned or None."""
        gesture = self._owners[button]
        self._owners[button] = None
        return gesture

    def clear_all(self) -> None:
        """Free every button (operator cancel or invoke reset)."""
        for button in GestureButton:
            self._owners[button] = None

    def any_held(self) -> bool:
        """Return True while any button owns a running drag."""
        return any(gesture is not None and gesture.is_held for gesture in self._owners.values())
