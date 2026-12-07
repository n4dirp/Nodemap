"""Pure string logic for the minimap's compact node labels.

Kept free of Blender imports so it can be tested outside Blender.
"""

from __future__ import annotations

import re

# Dashes, slashes, and other punctuation act as hidden word boundaries: they
# split words like whitespace does, but never appear in the compact label.
_LABEL_SEPARATOR_RE = re.compile(r"[\s\-–—_/\\|:.]+")

_COMPACT_DEFAULT_CHARS_PER_WORD = 2


def _split_label_words(label: str) -> list[str]:
    """Split a label into words on whitespace and hidden separator characters."""
    return [word for word in _LABEL_SEPARATOR_RE.split(label) if word]


def _compact_node_label(label: str, chars_per_word: int = _COMPACT_DEFAULT_CHARS_PER_WORD) -> str:
    """Return the compact form of a node label for the minimap.

    ``chars_per_word`` sets how many characters each word contributes. A
    single-word label keeps one more character than that, and a label with
    three or more words keeps the initials of its first ``chars_per_word + 1``
    words, so short labels keep a little more context. With the default of two,
    ``Math`` becomes ``Mat``, ``Mix Shader`` becomes ``Mi Sh``, and ``RGB to
    BW`` becomes ``RtB``. Separator characters such as ``-`` and ``_`` act as
    hidden word boundaries and are never drawn, so ``Mix-Shader`` reads like
    ``Mix Shader``. A leading symbol or emoji is kept on its own, and the
    original casing is preserved. A label with no visible text, such as a
    whitespace-only custom label, returns an empty string.
    """
    label = label.strip()
    if not label:
        return ""
    # An emoji or symbol can span several bytes; only treat it as its own title
    # when the first character takes more than two bytes of UTF-8.
    if len(label[0].encode("utf-8")) > 2:
        return label[0]
    words = _split_label_words(label)
    if not words:
        # A label made only of separator characters keeps its first two characters.
        return label[:2]
    if len(words) == 1:
        return words[0][: chars_per_word + 1]
    if len(words) == 2:
        return words[0][:chars_per_word] + " " + words[1][:chars_per_word]
    return "".join(word[0] for word in words[: chars_per_word + 1])
