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
        group="left",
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
    "ZOOM_IN",
    "ZOOM_OUT",
    "ALL",
    "VIEW",
    "SELECTED",
    "DRAG",
    "FOLLOW",
)

# Placement-zone order for grouped menus: left chrome (list toggle, type list
# menu, follow toggle), frame row, zoom pair, move handle.
GROUPS: tuple[str, ...] = ("left", "frame", "zoom", "move")


def _group_button_ids(visible_ids: list[str], group: str) -> list[str]:
    """Return the visible ids of *group* in draw order."""
    return [button_id for button_id in BUTTON_ORDER if BUTTONS[button_id].group == group and button_id in visible_ids]


def _visible_button_ids(settings) -> list[str]:
    """Return ids of enabled minimap buttons in draw order."""
    if not bool(getattr(settings, "use_interactive", False)):
        return []
    return [
        button_id
        for button_id in BUTTON_ORDER
        if getattr(settings, BUTTONS[button_id].pref_attr, True)
        and (BUTTONS[button_id].requires_attr is None or getattr(settings, BUTTONS[button_id].requires_attr, True))
    ]


def _row_xs(row_right_x: float, count: int, size: int) -> list[int]:
    """Return integer x origins for a right-anchored row of *count* buttons.

    A single rounded origin with integer steps keeps every shared edge on the
    exact same pixel, so neighboring borders coincide instead of overlapping
    or leaving a fractional gap.
    """
    if count <= 0:
        return []
    origin_x = round(row_right_x - (count - 1) * size)
    return [origin_x + button_index * size for button_index in range(count)]


def _row_fill_geometry(
    button_x: float,
    button_w: float,
    index: int,
    count: int,
    border_width: float,
    radius: float,
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Return ``(fill_x, fill_width, radii)`` for a combined-row button fill.

    The fill is inset by *border_width* on the row's outer edges and by half
    of *border_width* at each seam, so the shared outline between adjacent
    buttons is centered. Only the row's external corners round; seam corners
    use ``border_width / 2`` to avoid overlapping fills.
    """
    bw = border_width
    half_bw = bw / 2.0
    inner_radius = max(0.0, radius - bw)
    seam_radius = max(0.0, half_bw)

    # Horizontal insets: bw on outer edges, half_bw at seams.
    left_inset = bw if index == 0 else half_bw
    right_inset = bw if index == count - 1 else half_bw
    fill_x = button_x + left_inset
    fill_width = button_w - left_inset - right_inset

    # Per-corner radii (TL, TR, BR, BL).
    radii: list[float] = [0.0, 0.0, 0.0, 0.0]
    if index == 0:
        radii[0] = inner_radius  # TL
        radii[3] = inner_radius  # BL
    if index == count - 1:
        radii[1] = inner_radius  # TR
        radii[2] = inner_radius  # BR
    # Seam corners get a small radius so fills don't overlap.
    if index > 0:
        radii[0] = seam_radius  # TL
        radii[3] = seam_radius  # BL
    if index < count - 1:
        radii[1] = seam_radius  # TR
        radii[2] = seam_radius  # BR

    return (fill_x, fill_width, (radii[0], radii[1], radii[2], radii[3]))
