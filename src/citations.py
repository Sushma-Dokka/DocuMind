"""Turns citations into small badges and finds the source line closest to an answer."""
from __future__ import annotations

import re
from typing import Any, Sequence

from src.retriever import tokenize

_CITATION = re.compile(r"\[([^\[\]]*?, (?:p\. \d+|image|text)(?:\s*;[^\[\]]*)?)\](?!\()")
_SPECIAL = re.compile(r"([\\`*_~$:\[\]<>])")
MAX_LINE = 220


def escape_markdown(text: str) -> str:
    """Show document text literally, so it cannot change the page's formatting."""
    return _SPECIAL.sub(r"\\\1", text)


def badge_citations(answer: str) -> str:
    """Render '[file.pdf, p. 3]' as a small grey badge, smaller than the answer text."""

    def badge(match: re.Match[str]) -> str:
        parts = [p.strip() for p in match.group(1).split(";")]
        return " ".join(f":gray-badge[{escape_markdown(p.replace(', ', ' · '))}]" for p in parts)

    return _CITATION.sub(badge, answer)


def closest_line(chunk_text: str, answer: str, citation: str) -> str:
    """Pick the source sentence sharing the most words with the text that cites it.

    This is a word-overlap match to help the reader check, not proof of support.
    """
    label = citation[1:-1]
    citing = [part for part in re.split(r"\n+|(?<=\])[.!?]?\s+", answer) if label in part]
    wanted = set(tokenize(" ".join(citing).replace(label, "")))
    lines = [s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+", chunk_text) if s.strip()]
    if not wanted or not lines:
        return ""
    best = max(lines, key=lambda line: len(wanted & set(tokenize(line))))
    if len(wanted & set(tokenize(best))) < 2:
        return ""
    return best if len(best) <= MAX_LINE else best[:MAX_LINE].rstrip() + "…"


def used_references(answer: str, sources: Sequence[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return (citation, source_line) pairs, one for each distinct line the answer relies on."""
    parts = [p for p in re.split(r"\n+|(?<=\])[.!?]?\s+", answer) if p.strip()]
    found: dict[tuple[str, str], None] = {}
    for source in sources:
        citation = source["citation"]
        label = re.compile(re.escape(citation[1:-1]) + r"(?!\d)")
        lines = [closest_line(source["text"], p, citation) for p in parts if label.search(p)]
        if lines:
            for line in [l for l in lines if l] or [""]:
                found[(citation, line)] = None
    return list(found)


def shrink_headings(answer: str) -> str:
    """Keep headings in answers close to body size."""
    return re.sub(r"(?m)^#{1,3}\s+", "#### ", answer)
