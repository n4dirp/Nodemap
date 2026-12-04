"""Define the canonical minimap content layers and their draw order."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Layer:
    """Describe a map-content visual layer and how it is transformed."""

    name: str
    in_content_matrix: bool = True


CONTENT_LAYERS: tuple[Layer, ...] = (
    Layer("frames"),
    Layer("zone_fills"),
    Layer("wires"),
    Layer("wire_highlight"),
    Layer("backdrops"),
    Layer("borders"),
    Layer("highlight"),
    Layer("markers"),
    Layer("socket"),
    Layer("reroute"),
    Layer("labels", in_content_matrix=False),
)
