"""
sentence_splitter.py — Streaming sentence boundary detector.

Fed token-by-token from the LLM, emits complete sentences as soon
as a boundary is detected.  This is the critical piece that enables
low-latency TTS: we don't wait for the full LLM response.

The splitter handles common abbreviations (Mr., Dr., U.S., etc.),
decimal numbers, ellipses, and other tricky cases without any
external dependencies.
"""

from __future__ import annotations

import re

# Abbreviations that should NOT be treated as sentence boundaries
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "ave",
        "gen",
        "gov",
        "sgt",
        "cpl",
        "pvt",
        "capt",
        "lt",
        "col",
        "vs",
        "etc",
        "approx",
        "dept",
        "est",
        "vol",
        "fig",
        "inc",
        "ltd",
        "corp",
        "co",
        "no",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
        "i.e",
        "e.g",
        "u.s",
        "u.k",
    }
)

# Regex to find potential sentence boundaries
_BOUNDARY_RE = re.compile(
    r"""
    (?<=[.!?])        # lookbehind: sentence-ending punctuation
    (?:\s+|$)         # followed by whitespace or end of string
    """,
    re.VERBOSE,
)


class SentenceSplitter:
    """
    Streaming sentence splitter for LLM token output.

    Usage
    -----
    >>> splitter = SentenceSplitter()
    >>> for token in llm_stream:
    ...     sentences = splitter.feed(token)
    ...     for s in sentences:
    ...         tts.synthesize(s)
    >>> final = splitter.flush()
    """

    def __init__(self) -> None:
        self._buffer: str = ""

    def feed(self, token: str) -> list[str]:
        """
        Feed a token and return any complete sentences found.

        Parameters
        ----------
        token : str
            The next token from the LLM stream.

        Returns
        -------
        list[str]
            Zero or more complete sentences.
        """
        self._buffer += token
        sentences: list[str] = []

        while True:
            boundary = self._find_boundary()
            if boundary is None:
                break

            sentence = self._buffer[:boundary].strip()
            self._buffer = self._buffer[boundary:].lstrip()

            if sentence:
                sentences.append(sentence)

        return sentences

    def flush(self) -> str:
        """Return any remaining buffered text (end of response)."""
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining

    def reset(self) -> None:
        """Clear the buffer."""
        self._buffer = ""

    # ── Internal boundary detection ─────────────────────────────────────
    def _find_boundary(self) -> int | None:
        """
        Find the position of the first valid sentence boundary.

        Returns the index *after* the boundary (i.e. the split point),
        or None if no boundary is found.
        """
        for match in _BOUNDARY_RE.finditer(self._buffer):
            pos = match.start()  # position of the whitespace after punctuation

            # The punctuation character is at pos - 1 (due to lookbehind)
            # but we need to check what comes before it
            punct_pos = pos  # first char of the whitespace
            # Find the actual punctuation position
            text_before = self._buffer[:punct_pos].rstrip()
            if not text_before:
                continue

            last_char = text_before[-1]

            # Skip if this is not actually sentence-ending punctuation
            if last_char not in ".!?":
                continue

            # ── Guard: abbreviation ─────────────────────────────────
            if last_char == ".":
                word_before = self._extract_word_before(text_before)
                if word_before.lower().rstrip(".") in _ABBREVIATIONS:
                    continue

                # Guard: decimal number (e.g., "3.14")
                if self._is_decimal_dot(text_before):
                    continue

                # Guard: ellipsis "..."
                if text_before.endswith("..."):
                    # Treat ellipsis as a valid boundary
                    pass

                # Guard: single letter abbreviation (A. B. C.)
                if len(word_before) == 2 and word_before[0].isupper():
                    continue

            # Valid boundary found — return position after punctuation + space
            return match.end()

        return None

    @staticmethod
    def _extract_word_before(text: str) -> str:
        """Extract the last word (including trailing period) from text."""
        # Find the last whitespace or start of string
        stripped = text.rstrip()
        last_space = stripped.rfind(" ")
        if last_space == -1:
            return stripped
        return stripped[last_space + 1 :]

    @staticmethod
    def _is_decimal_dot(text: str) -> bool:
        """Check if the last period is part of a decimal number."""
        stripped = text.rstrip()
        if not stripped.endswith("."):
            return False

        # Look at character before the period
        before_dot = stripped[:-1]
        return bool(before_dot and before_dot[-1].isdigit())
