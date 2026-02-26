"""
text_normalizer.py — Clean LLM output for spoken TTS delivery.

Converts raw LLM text (which may contain markdown, LaTeX, emojis,
and non-Latin characters) into clean spoken English suitable for
a text-to-speech engine.

Usage
-----
    >>> from utils.text_normalizer import normalize_for_tts
    >>> normalize_for_tts(r"\\(5 \\times 5\\) is **twenty-five**")
    '5 times 5 is twenty-five'
"""

from __future__ import annotations

import re

# Pre-compiled patterns for performance (called on every sentence)
_LATEX_OPEN = re.compile(r"\\[\(\[]")
_LATEX_CLOSE = re.compile(r"\\[\)\]]")
_LATEX_TIMES = re.compile(r"\\times")
_LATEX_DIV = re.compile(r"\\div")
_LATEX_PM = re.compile(r"\\pm")
_LATEX_APPROX = re.compile(r"\\approx")
_LATEX_NEQ = re.compile(r"\\neq")
_LATEX_LEQ = re.compile(r"\\leq")
_LATEX_GEQ = re.compile(r"\\geq")
_LATEX_FRAC = re.compile(r"\\frac\{([^}]*)\}\{([^}]*)\}")
_LATEX_SQRT = re.compile(r"\\sqrt\{([^}]*)\}")
_LATEX_CMD = re.compile(r"\\[a-zA-Z]+")
_LATEX_BRACES = re.compile(r"[{}]")
_CODE_BLOCK = re.compile(r"```[^`]*```")
_INLINE_CODE = re.compile(r"`([^`]*)`")
_MD_BOLD_ITALIC = re.compile(r"\*{1,3}([^*]+)\*{1,3}")
_MD_UNDERSCORE = re.compile(r"_{1,3}([^_]+)_{1,3}")
_MD_HEADER = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_BULLET = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_NUMBERED = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)
_EMOJI = re.compile(
    r"[\U0001F300-\U0001F9FF\U00002600-\U000027BF\U0000FE00-\U0000FE0F"
    r"\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
    r"\U00002702-\U000027B0]"
)
_NON_LATIN = re.compile(r"[^\x00-\x7F\u00C0-\u024F]+")
_MULTI_SPACE = re.compile(r"\s+")
_CURRENCY_DOLLAR = re.compile(r"\$([0-9.,]+[a-zA-Z]*)")
_CURRENCY_POUND = re.compile(r"£([0-9.,]+[a-zA-Z]*)")


def normalize_for_tts(text: str) -> str:
    """Convert LLM output text into clean spoken English for TTS.

    Strips markdown, LaTeX, emojis, non-Latin chars, and converts
    math notation into spoken equivalents.

    Parameters
    ----------
    text : str
        Raw text from the LLM (may contain markdown, LaTeX, etc.).

    Returns
    -------
    str
        Clean text safe for text-to-speech synthesis.
    """
    # ── LaTeX math ──────────────────────────────────────────────────
    text = _LATEX_OPEN.sub("", text)
    text = _LATEX_CLOSE.sub("", text)
    # Spoken equivalents for common operators
    text = _LATEX_TIMES.sub("times", text)
    text = _LATEX_DIV.sub("divided by", text)
    text = _LATEX_PM.sub("plus or minus", text)
    text = _LATEX_APPROX.sub("approximately", text)
    text = _LATEX_NEQ.sub("not equal to", text)
    text = _LATEX_LEQ.sub("less than or equal to", text)
    text = _LATEX_GEQ.sub("greater than or equal to", text)
    text = _LATEX_FRAC.sub(r"\1 over \2", text)
    text = _LATEX_SQRT.sub(r"square root of \1", text)
    # Catch-all for remaining LaTeX commands
    text = _LATEX_CMD.sub("", text)
    text = _LATEX_BRACES.sub("", text)

    # ── Markdown ────────────────────────────────────────────────────
    text = _CODE_BLOCK.sub("", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _MD_BOLD_ITALIC.sub(r"\1", text)
    text = _MD_UNDERSCORE.sub(r"\1", text)
    text = _MD_HEADER.sub("", text)
    text = _BULLET.sub("", text)
    text = _NUMBERED.sub("", text)

    # ── Non-pronounceable content ───────────────────────────────────
    text = _EMOJI.sub("", text)
    text = _NON_LATIN.sub("", text)

    # ── Common Symbols ──────────────────────────────────────────────
    text = _CURRENCY_DOLLAR.sub(r"\1 dollars", text)
    text = _CURRENCY_POUND.sub(r"\1 pounds", text)
    text = text.replace("%", " percent ")
    text = text.replace("&", " and ")
    text = text.replace("@", " at ")

    # ── Final cleanup ───────────────────────────────────────────────
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()
