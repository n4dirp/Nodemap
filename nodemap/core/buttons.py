"""Define the minimap button registry and pure button layout helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ButtonKind(StrEnum):
    """Classify how a minimap button looks and what it does."""

    TOOL = "TOOL"
    REGULAR = "REGULAR"


class PressStyle(StrEnum):
    """Classify how a minimap button is activated."""

    CLICK = "CLICK"
    DRAG = "DRAG"


@dataclass(frozen=True)
class ButtonDef:
    """Describe one minimap button; static data only, no behavior callbacks."""

    id: str
    label: str
    kind: ButtonKind
    group: str
    press_style: PressStyle
    pref_attr: str
    icon: str
    action: str | None = None
    toggle_attr: str | None = None
    menu_group: str = "frame"
    menu_label: str | None = None
    list_animation: bool = False
    requires_attr: str | None = None


BUTTONS: dict[str, ButtonDef] = {
    "SELECTED": ButtonDef(
        id="SELECTED",
        label="Frame Selected",
        kind=ButtonKind.TOOL,
        group="frame",
        press_style=PressStyle.CLICK,
        pref_attr="show_frame_selected_button",
        icon="SELECTED",
        action="SELECTED",
    ),
    "VIEW": ButtonDef(
        id="VIEW",
        label="Frame View",
        kind=ButtonKind.TOOL,
        group="frame",
        press_style=PressStyle.CLICK,
        pref_attr="show_frame_view_button",
        icon="VIEW",
        action="VIEW",
    ),
    "ALL": ButtonDef(
        id="ALL",
        label="Frame All",
        kind=ButtonKind.TOOL,
        group="frame",
        press_style=PressStyle.CLICK,
        pref_attr="show_frame_all_button",
        icon="ALL",
        action="ALL",
    ),
    "ZOOM_OUT": ButtonDef(
        id="ZOOM_OUT",
        label="Zoom Out",
        kind=ButtonKind.TOOL,
        group="zoom",
        press_style=PressStyle.CLICK,
        pref_attr="show_zoom_buttons",
        icon="ZOOM_OUT",
        action="ZOOM_OUT",
        menu_label="Zoom Buttons",
    ),
    "ZOOM_IN": ButtonDef(
        id="ZOOM_IN",
        label="Zoom In",
        kind=ButtonKind.TOOL,
        group="zoom",
        press_style=PressStyle.CLICK,
        pref_attr="show_zoom_buttons",
        icon="ZOOM_IN",
        action="ZOOM_IN",
        menu_label="Zoom Buttons",
    ),
    "LIST": ButtonDef(
        id="LIST",
        label="List Toggle",
        kind=ButtonKind.REGULAR,
        group="left",
        press_style=PressStyle.CLICK,
        pref_attr="show_list_toggle_button",
        icon="LIST",
        toggle_attr="show_type_list",
        menu_group="list",
        list_animation=True,
    ),
    "LIST_MENU": ButtonDef(
        id="LIST_MENU",
        label="Type List Menu",
        kind=ButtonKind.REGULAR,
        group="left",
        press_style=PressStyle.CLICK,
        pref_attr="show_type_list_menu_button",
        icon="LIST_MENU",
        action="LIST_MENU",
        menu_label="Type List Menu",
        requires_attr="show_type_list",
    ),
    "FOLLOW": ButtonDef(
        id="FOLLOW",
        label="Follow View",
        kind=ButtonKind.REGULAR,
        group="view",
        press_style=PressStyle.CLICK,
        pref_attr="show_follow_view_button",
        icon="FOLLOW_VIEW",
        toggle_attr="use_follow_view",
    ),
    "DRAG": ButtonDef(
        id="DRAG",
        label="Move Handle",
        kind=ButtonKind.REGULAR,
        group="move",
        press_style=PressStyle.DRAG,
        pref_attr="show_move_button",
        icon="DRAG",
        menu_group="move",
    ),
}

# Order defines the paint order, the left-to-right order within the frame and
# zoom rows, and the cull priority of those rows when space is tight.
BUTTON_ORDER: tuple[str, ...] = (
    "SELECTED",
    "VIEW",
    "ALL",
    "ZOOM_IN",
    "ZOOM_OUT",
    "LIST",
    "LIST_MENU",
    "FOLLOW",
    "DRAG",
)

# Display order for the Buttons visibility submenu (frame entries
# most-used-first, unlike the draw row order above).
MENU_ORDER: tuple[str, ...] = (
    "LIST",
    "LIST_MENU",
    "FOLLOW",
    "ALL",
    "VIEW",
    "SELECTED",
    "ZOOM_IN",
    "ZOOM_OUT",
    "DRAG",
)

# Placement-zone order for grouped menus: left chrome, follow toggle, frame
# row, zoom pair, move handle.
GROUPS: tuple[str, ...] = ("left", "view", "frame", "zoom", "move")


def _group_button_ids(visible_ids: list[str], group: str) -> list[str]:
    """Return the visible ids of *group* in draw order.

    Pure helper with no Blender dependency.
    """
    return [button_id for button_id in BUTTON_ORDER if BUTTONS[button_id].group == group and button_id in visible_ids]


def _visible_button_ids(settings) -> list[str]:
    """Return ids of enabled minimap buttons in draw order.

    Pure helper with no Blender dependency.
    """
    if not bool(getattr(settings, "use_interactive", False)):
        return []
    return [
        button_id
        for button_id in BUTTON_ORDER
        if getattr(settings, BUTTONS[button_id].pref_attr, True)
        and (
            BUTTONS[button_id].requires_attr is None
            or getattr(settings, BUTTONS[button_id].requires_attr, True)
        )
    ]


def _row_xs(row_right_x: float, count: int, size: int) -> list[int]:
    """Return integer x origins for a right-anchored row of *count* buttons.

    A single rounded origin with integer steps keeps every shared edge at the
    exact same pixel, so neighboring borders coincide instead of overlapping
    or leaving a fractional gap. Pure helper with no Blender dependency.
    """
    if count <= 0:
        return []
    origin_x = round(row_right_x - (count - 1) * size)
    return [origin_x + button_index * size for button_index in range(count)]


def _row_hover_geometry(
    button_x: float, button_w: float, index: int, count: int, hover_radius: float
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Return ``(hover_x, hover_width, radii)`` for a combined-row button overlay.

    The overlay insets one pixel on both sides so it never paints over the
    row's border strokes; only the row's external corners round. Pure helper
    with no Blender dependency.
    """
    if index == 0:
        return (button_x + 1, button_w - 2, (hover_radius, 0.0, 0.0, hover_radius))
    if index == count - 1:
        return (button_x + 1, button_w - 2, (0.0, hover_radius, hover_radius, 0.0))
    return (button_x + 1, button_w - 2, (0.0, 0.0, 0.0, 0.0))


def _row_radii(index: int, count: int, radius: float) -> tuple[float, float, float, float]:
    """Return per-corner radii for a combined-row button (Blender align style).

    Only the row's external corners round; inner corners stay square. Order
    is top-left, top-right, bottom-right, bottom-left. Pure helper with no
    Blender dependency.
    """
    if index == 0:
        return (radius, 0.0, 0.0, radius)
    if index == count - 1:
        return (0.0, radius, radius, 0.0)
    return (0.0, 0.0, 0.0, 0.0)


def _cull_row_ids(
    row_ids: list[str],
    row_right_x: float,
    button_size: float,
    left_limit: float,
    priority: tuple[str, ...],
) -> list[str]:
    """Return the ids of a right-anchored combined row that fit in the space.

    *left_limit* is the smallest x the row's leftmost button may use; anything
    smaller overflows the left padding or collides with the chrome there. When
    space is tight, hide buttons progressively in *priority* order. Pure helper
    with no Blender dependency.
    """
    # Work on a copy so culling never affects the caller's order.
    kept = list(row_ids)
    while kept:
        count = len(kept)
        row_left_x = row_right_x - (count - 1) * button_size if count else row_right_x
        if row_left_x >= left_limit:
            break
        # Hide next priority button that is still visible.
        to_hide: str | None = None
        for candidate in priority:
            if candidate in kept:
                to_hide = candidate
                break
        if to_hide is None:
            # Fallback: hide leftmost (first in current order).
            to_hide = kept[0]
        kept = [button_id for button_id in kept if button_id != to_hide]
    return kept
