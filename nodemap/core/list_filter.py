"""Provide pure filtering logic for the minimap type list."""

from __future__ import annotations

_ROW_HEADER = "header"
_ROW_CHILD = "child"

# Quick-filter chips narrow the list to matching nodes; every active chip must
# match, and the result composes with the text query as a pre-pass.
CHIP_SELECTED = "SELECTED"
CHIP_IN_VIEW = "IN_VIEW"
CHIP_MUTED = "MUTED"
CHIP_UNLINKED = "UNLINKED"
FILTER_CHIPS: tuple[str, ...] = (CHIP_IN_VIEW, CHIP_MUTED, CHIP_UNLINKED, CHIP_SELECTED)
CHIP_LABELS: dict[str, str] = {
    CHIP_IN_VIEW: "In View",
    CHIP_MUTED: "Muted",
    CHIP_UNLINKED: "Unlinked",
    CHIP_SELECTED: "Selected",
}

# Per-node chip traits recorded at compile time (bit flags).
TRAIT_SELECTED: int = 1
TRAIT_MUTED: int = 2
TRAIT_HIDDEN: int = 4
TRAIT_UNLINKED: int = 8
TRAIT_FRAME: int = 16
TRAIT_GROUP: int = 32


def normalize_query(query: str, case_sensitive: bool = False) -> str:
    """Strip surrounding whitespace and lowercase the query unless case sensitive."""
    stripped = query.strip()
    return stripped if case_sensitive else stripped.lower()


def _candidates(text: str | tuple[str, ...]) -> tuple[str, ...]:
    """Return the individual terms to compare against a search query."""
    if isinstance(text, str):
        return (text,)
    return text


def matches(
    query: str,
    text: str | tuple[str, ...],
    exact_match: bool = False,
    case_sensitive: bool = False,
) -> bool:
    """Return True when *text* matches *query*.

    *query* is expected to be pre-normalized (see ``normalize_query``); an
    empty query never matches. A tuple *text* is matched term by term.
    """
    if not query:
        return False
    for candidate in _candidates(text):
        value = candidate if case_sensitive else candidate.lower()
        if (value == query) if exact_match else (query in value):
            return True
    return False


def match_span(query: str, text: str, case_sensitive: bool = False) -> int:
    """Return the start index of the first *query* match in *text*, or -1.

    The returned index is into the original *text*, so lowercasing preserves
    positions for case-insensitive matching.
    """
    if not query:
        return -1
    return text.find(query) if case_sensitive else text.lower().find(query)


def bounds_in_view(bounds, view_rect) -> bool:
    """Return True when a node's tree-space bounds overlap the viewport rect.

    Missing bounds or viewport rect count as in view, so the first frames never
    report an empty result.
    """
    if bounds is None or view_rect is None:
        return True
    x, y, width, height = bounds
    left, bottom, right, top = view_rect
    return x < right and x + width > left and y < top and y + height > bottom


def _chip_matches(chip: str, traits: int, bounds, view_rect) -> bool:
    """Return True when a node with the given traits passes *chip*."""
    if chip == CHIP_SELECTED:
        return bool(traits & TRAIT_SELECTED)
    if chip == CHIP_MUTED:
        return bool(traits & TRAIT_MUTED)
    if chip == CHIP_UNLINKED:
        return not (traits & TRAIT_FRAME) and bool(traits & TRAIT_UNLINKED)
    if chip == CHIP_IN_VIEW:
        return bounds_in_view(bounds, view_rect)
    return True


def filter_chip_nodes(
    children: dict[str, list[str]],
    chips: frozenset[str] | set[str],
    traits: dict[str, int],
    bounds: dict[str, tuple[float, float, float, float]] | None = None,
    view_rect: tuple[float, float, float, float] | None = None,
) -> frozenset[str] | None:
    """Return the node names passing every active quick-filter chip.

    Returns None when no chip is active (draw everything). In View is ignored
    when the node bounds or the viewport rect are missing, so the first frames
    never hide everything.
    """
    active = [chip for chip in FILTER_CHIPS if chip in chips]
    if not active:
        return None
    keep: set[str] = set()
    for names in children.values():
        for name in names:
            node_traits = traits.get(name, 0)
            node_bounds = bounds.get(name) if bounds is not None else None
            if all(_chip_matches(chip, node_traits, node_bounds, view_rect) for chip in active):
                keep.add(name)
    return frozenset(keep)


def narrow_by_chips(
    type_stats: dict[str, int],
    children: dict[str, list[str]],
    keep: frozenset[str] | set[str],
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Return type counts and child lists restricted to the *keep* node names.

    Groups without a kept node are dropped, and each count becomes the number
    of kept children so headers report the filtered totals.
    """
    stats: dict[str, int] = {}
    narrowed: dict[str, list[str]] = {}
    for label, names in children.items():
        kept = [name for name in names if name in keep]
        if not kept:
            continue
        narrowed[label] = kept
        stats[label] = len(kept)
    return stats, narrowed


def _child_terms(
    name: str, search_terms: dict[str, tuple[str, ...]] | None, labels_only: bool = False
) -> tuple[str, ...]:
    """Return the searchable terms for a child node name.

    Prefers the caller-provided *search_terms* entry and falls back to the bare
    name when absent.
    """
    if search_terms is not None:
        terms = search_terms.get(name)
        if terms is not None:
            if labels_only:
                return tuple(term for term in terms if term != name)
            return terms
    return () if labels_only else (name,)


def filter_matching_nodes(
    type_stats: dict[str, int],
    children: dict[str, list[str]],
    query: str,
    search_terms: dict[str, tuple[str, ...]] | None = None,
    exact_match: bool = False,
    case_sensitive: bool = False,
    labels_only: bool = False,
) -> frozenset[str] | None:
    """Return the node names to keep under *query*, or None when not filtering.

    Mirrors the row rules of :func:`filter_type_list`: every child of a
    label-matching type stays, plus any child that matches by name.
    """
    norm = normalize_query(query, case_sensitive)
    if not norm:
        return None
    keep: set[str] = set()
    for label, _count in type_stats.items():
        names = children.get(label, ())
        if matches(norm, label, exact_match, case_sensitive):
            keep.update(names)
            continue
        for name in names:
            if matches(norm, _child_terms(name, search_terms, labels_only), exact_match, case_sensitive):
                keep.add(name)
    return frozenset(keep)


def filter_type_list(
    type_stats: dict[str, int],
    children: dict[str, list[str]],
    expanded: set[str],
    query: str,
    search_terms: dict[str, tuple[str, ...]] | None = None,
    exact_match: bool = False,
    case_sensitive: bool = False,
    labels_only: bool = False,
) -> tuple[list[tuple[str, int]], set[str], dict[str, list[str]]]:
    """Filter node-type rows by *query* and resolve the effective expansion.

    A type stays visible when its label matches or when at least one child
    node matches; the display count is the full type count for label matches
    and the number of matching children otherwise. Types whose only matches
    are children join the returned expansion set, and the caller's *expanded*
    set is never mutated. With an empty *query* the input is returned
    unchanged.
    """
    norm = normalize_query(query, case_sensitive)
    if not norm:
        return [(label, count) for label, count in type_stats.items()], set(expanded), dict(children)

    def _child_match(name: str) -> bool:
        return matches(norm, _child_terms(name, search_terms, labels_only), exact_match, case_sensitive)

    def _label_rank(label: str) -> int:
        value = label if case_sensitive else label.lower()
        if exact_match:
            return 0 if value == norm else 2
        if value.startswith(norm):
            return 0
        if norm in value:
            return 1
        return 2

    visible: list[tuple[int, str, int]] = []
    effective = set(expanded)
    filtered_children: dict[str, list[str]] = {}
    for label, count in type_stats.items():
        names = children.get(label, [])
        matched = [name for name in names if _child_match(name)]
        filtered_children[label] = matched
        if matches(norm, label, exact_match, case_sensitive):
            visible.append((_label_rank(label), label, count))
            continue
        if not names:
            continue
        if len(names) == 1:
            if _child_match(names[0]):
                visible.append((2, label, count))
        else:
            if matched:
                visible.append((2, label, len(matched)))
                effective.add(label)
    # Relevance order: label starts-with, then label contains, then child
    # matches; stable within each rank. The caller keeps this order while a
    # query is active instead of applying its name/count sort.
    visible.sort(key=lambda item: (item[0], item[1] if case_sensitive else item[1].lower()))
    return [(label, count) for _rank, label, count in visible], effective, filtered_children


def flat_type_nodes(
    children: dict[str, list[str]],
    query: str,
    search_terms: dict[str, tuple[str, ...]] | None = None,
    exact_match: bool = False,
    case_sensitive: bool = False,
    labels_only: bool = False,
) -> list[tuple[str, str]]:
    """Return ``(label, node_name)`` rows for the ungrouped type list.

    Every node gets its own row, with no type headers, counts, or expansion.
    """
    norm = normalize_query(query, case_sensitive)
    rows: list[tuple[str, str]] = []
    for label, names in children.items():
        if norm and matches(norm, label, exact_match, case_sensitive):
            rows.extend((label, name) for name in names)
            continue
        for name in names:
            if not norm or matches(norm, _child_terms(name, search_terms, labels_only), exact_match, case_sensitive):
                rows.append((label, name))
    rows.sort(key=lambda row: row[1] if case_sensitive else row[1].lower())
    return rows


def _iter_type_list_layout(
    entries: list[tuple[str, str, float, int]],
    children: dict[str, list[str]],
    expanded: set,
    row_h: float,
):
    """Yield `(kind, label, node_name, local_y_top)` for each list row."""
    y = 0.0

    for label, _count_text, _count_w, count in entries:
        yield (_ROW_HEADER, label, None, y)
        y -= row_h

        if count > 1 and label in expanded:
            for node_name in children.get(label, ()):
                yield (_ROW_CHILD, label, node_name, y)
                y -= row_h


def iter_flat_list_layout(
    nodes: list[tuple[str, str]],
    row_h: float,
):
    """Yield `(kind, label, node_name, local_y_top)` for each flat node row."""
    y = 0.0

    for label, node_name in nodes:
        yield (_ROW_CHILD, label, node_name, y)
        y -= row_h
