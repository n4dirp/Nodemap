"""Pure string logic for the minimap's compact node labels.

Kept free of Blender imports so it can be tested outside Blender.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

# Dashes, slashes, and other punctuation act as hidden word boundaries: they
# split words like whitespace does, but never appear in the compact label.
# Full-width forms are included so CJK labels split on their own punctuation.
_LABEL_SEPARATOR_RE = re.compile(r"[\s\-–—_/\\|:.：、，・。！？；]+")

_COMPACT_DEFAULT_CHARS_PER_WORD = 3

_COMBINING_CATEGORIES = frozenset({"Mn", "Mc", "Me"})
_ZWJ = "\u200d"


def _split_label_words(label: str) -> list[str]:
    """Split a label into words on whitespace and hidden separator characters."""
    return [word for word in _LABEL_SEPARATOR_RE.split(label) if word]


def _is_regional_indicator(char: str) -> bool:
    """Return whether a character is a regional indicator used in flag emoji."""
    return "\U0001f1e6" <= char <= "\U0001f1ff"


def _is_cluster_extension(char: str) -> bool:
    """Return whether a character extends the grapheme cluster before it."""
    if char == _ZWJ or unicodedata.category(char) in _COMBINING_CATEGORIES:
        return True
    # Variation selectors and emoji skin-tone modifiers attach to a base glyph.
    if "\ufe00" <= char <= "\ufe0f" or "\U000e0100" <= char <= "\U000e01ef":
        return True
    return "\U0001f3fb" <= char <= "\U0001f3ff"


def _iter_graphemes(text: str) -> Iterator[str]:
    """Yield grapheme clusters, keeping combining marks and emoji sequences intact."""
    index = 0
    length = len(text)
    while index < length:
        start = index
        index += 1
        # A regional-indicator pair forms a single flag grapheme.
        if _is_regional_indicator(text[start]) and index < length and _is_regional_indicator(text[index]):
            index += 1
        while index < length:
            char = text[index]
            if char == _ZWJ:
                index = min(index + 2, length)
            elif _is_cluster_extension(char):
                index += 1
            else:
                break
        yield text[start:index]


def _truncate_graphemes(text: str, limit: int) -> str:
    """Return the first ``limit`` grapheme clusters of ``text``."""
    if limit <= 0:
        return ""
    clusters: list[str] = []
    for cluster in _iter_graphemes(text):
        if len(clusters) >= limit:
            break
        clusters.append(cluster)
    return "".join(clusters)


def _is_symbol_cluster(cluster: str) -> bool:
    """Return whether a cluster is a symbol or emoji rather than a letter."""
    return unicodedata.category(cluster[0]).startswith("S")


def _split_leading_symbols(word: str) -> tuple[str, str]:
    """Split leading symbol clusters from the letters that follow them."""
    symbols = ""
    index = 0
    for cluster in _iter_graphemes(word):
        if not _is_symbol_cluster(cluster):
            break
        symbols += cluster
        index += len(cluster)
    return symbols, word[index:]


def _compact_node_label(label: str, chars_per_word: int = _COMPACT_DEFAULT_CHARS_PER_WORD) -> str:
    """Return the compact form of a node label for the minimap.

    ``chars_per_word`` sets how many leading characters every word contributes,
    regardless of how many words the label has. Words shorter than that are kept
    whole, words are joined by a single space, and the original casing is
    preserved. Characters are counted as grapheme clusters, so combining marks,
    emoji sequences, and flags are never split. With the default of three,
    ``Math`` becomes ``Mat``, ``Mix Shader`` becomes ``Mix Sha``, and ``Set
    Position Geometry`` becomes ``Set Pos Geo``. Separator characters such as
    ``-``, ``_``, and full-width CJK punctuation act as hidden word boundaries
    and are never drawn, so ``Mix-Shader`` reads like ``Mix Shader``. A leading
    symbol or emoji is kept as its own token, so a palette emoji followed by
    ``Palette`` becomes the emoji followed by ``Pal``. A label with no visible
    text, such as a whitespace-only custom label, returns an empty string.
    """
    label = label.strip()
    if not label:
        return ""
    chars = max(1, int(chars_per_word))
    words = _split_label_words(label)
    if not words:
        # A label made only of separator characters keeps a short prefix.
        return _truncate_graphemes(label, chars)

    symbols, rest = _split_leading_symbols(words[0])
    tokens: list[str] = []
    if symbols:
        tokens.append(symbols)
        if rest:
            tokens.append(_truncate_graphemes(rest, chars))
    else:
        tokens.append(_truncate_graphemes(words[0], chars))
    tokens.extend(_truncate_graphemes(word, chars) for word in words[1:])
    return " ".join(tokens)
