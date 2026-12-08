"""Provide pure rect geometry helpers for the minimap.

Rects are ``(left, bottom, right, top)`` tuples. The helpers are agnostic to
which space a rect lives in, so the same code serves tree-space bounds, map
pixels, and editor viewport rects. Nothing here touches Blender or runtime
state, which keeps it unit-testable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.state import Rect

# Below this size a rect is treated as a point: dividing by its extent would
# otherwise produce an unbounded scale.
DEFAULT_SIZE_EPSILON: float = 1e-6


def rect_size(rect: Rect) -> tuple[float, float]:
    """Return the width and height of *rect* as ``(width, height)``.

    The result may be negative for a rect whose edges are swapped.
    """
    return rect[2] - rect[0], rect[3] - rect[1]


def rect_clamped_size(rect: Rect, minimum: float = DEFAULT_SIZE_EPSILON) -> tuple[float, float]:
    """Return the width and height of *rect*, each floored at *minimum*.

    Use this before dividing by a rect extent, so a zero-width or zero-height
    rect yields a large finite value instead of an infinity or a NaN.
    """
    return max(rect[2] - rect[0], minimum), max(rect[3] - rect[1], minimum)


def rect_center(rect: Rect) -> tuple[float, float]:
    """Return the center of *rect* as ``(center_x, center_y)``."""
    return (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0


def rect_is_degenerate(rect: Rect) -> bool:
    """Return True when *rect* has no positive extent on either axis.

    Such a rect cannot be framed or fitted, so callers bail out rather than
    producing a NaN scale.
    """
    return rect[2] - rect[0] <= 0.0 or rect[3] - rect[1] <= 0.0


def rect_union(rect_a: Rect, rect_b: Rect) -> Rect:
    """Return the smallest rect containing both *rect_a* and *rect_b*."""
    return (
        min(rect_a[0], rect_b[0]),
        min(rect_a[1], rect_b[1]),
        max(rect_a[2], rect_b[2]),
        max(rect_a[3], rect_b[3]),
    )


def rect_lerp(rect_a: Rect, rect_b: Rect, factor: float) -> Rect:
    """Return *rect_a* interpolated toward *rect_b* by *factor* in [0, 1]."""
    return (
        rect_a[0] + (rect_b[0] - rect_a[0]) * factor,
        rect_a[1] + (rect_b[1] - rect_a[1]) * factor,
        rect_a[2] + (rect_b[2] - rect_a[2]) * factor,
        rect_a[3] + (rect_b[3] - rect_a[3]) * factor,
    )
