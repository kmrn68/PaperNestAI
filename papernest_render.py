"""How answers are shown: HTML for the conversation panel and the small settings file.

This module has no GUI-toolkit code, so it is tested without a window. It only
*displays* an ``Answer``. Whether sources are visible never changes the answer:
the engine always retrieves, grounds and validates with citations, and the
conversation is simply drawn again from the stored ``Answer`` objects.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from papernest_engine import Answer, default_cache_dir
from papernest_grounding import display_name


# --------------------------------------------------------------------------
# Settings (one small JSON file next to the cache, outside the project)
# --------------------------------------------------------------------------

def settings_path() -> Path:
    return default_cache_dir().parent / "settings.json"


def load_settings(path: Optional[Path] = None) -> dict:
    """Read saved settings. A missing or damaged file just means defaults."""
    try:
        data = json.loads(Path(path or settings_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(settings: dict, path: Optional[Path] = None) -> bool:
    """Write settings; returns False (and keeps running) if the disk refuses."""
    target = Path(path or settings_path())
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)
        return True
    except OSError:
        return False


def load_show_sources(path: Optional[Path] = None) -> bool:
    return load_settings(path).get("show_sources") is True      # default: hidden


def save_show_sources(value: bool, path: Optional[Path] = None) -> bool:
    settings = load_settings(path)
    settings["show_sources"] = bool(value)
    return save_settings(settings, path)


# --------------------------------------------------------------------------
# Views of an answer
# --------------------------------------------------------------------------

def contains_rtl(text: str) -> bool:
    return any(
        "֐" <= c <= "ࣿ" or "יִ" <= c <= "﷿" or "ﹰ" <= c <= "﻿"
        for c in text
    )


@dataclass(frozen=True)
class SourceView:
    number: int          # the n of [Source n]
    name: str            # file name prepared for display (the stored name is untouched)
    location: str
    excerpt: str
    score: float


def describe_location(chunk) -> str:
    if chunk.file.lower().endswith(".pdf"):
        return f"PDF page {chunk.page} · passage {chunk.chunk_index + 1}"
    return f"Word passage {chunk.chunk_index + 1} · page number unavailable"


def source_views(answer: Answer, excerpt_chars: int = 700) -> list[SourceView]:
    return [
        SourceView(
            number=number,
            name=display_name(result.chunk.file),
            location=describe_location(result.chunk),
            excerpt=result.chunk.text[:excerpt_chars],
            score=float(result.score),
        )
        for number, result in enumerate(answer.sources, start=1)
    ]


def answer_body(answer: Answer, show_sources: bool) -> str:
    """The answer text: with ``[Source n]`` markers only when sources are shown."""
    return answer.text if show_sources else answer.plain_text


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------

_HEADINGS = {"user": ("You", "#3159c9"), "assistant": ("PaperNest AI", "#087f70")}


def message_html(role: str, text: str, answer: Optional[Answer] = None, show_sources: bool = False) -> str:
    heading, color = _HEADINGS.get(role, ("PaperNest AI", "#64748b"))
    if role == "assistant" and answer is not None:
        text = answer_body(answer, show_sources)

    direction = "rtl" if contains_rtl(text) else "ltr"
    align = "right" if direction == "rtl" else "left"
    safe_text = html.escape(text).replace("\n", "<br>")
    block = (
        f'<p style="margin:14px 0 5px;color:{color};font-weight:700;font-size:14px">{heading}</p>'
        f'<p dir="{direction}" style="color:#17243b;text-align:{align};line-height:1.8;margin-top:3px">{safe_text}</p>'
    )

    if role == "assistant" and show_sources and answer is not None and answer.sources:
        block += '<p style="color:#64748b;font-size:12px;font-weight:700;margin:8px 0 4px">Sources used</p>'
        for view in source_views(answer):
            source_dir = "rtl" if contains_rtl(view.excerpt) else "ltr"
            source_align = "right" if source_dir == "rtl" else "left"
            block += (
                '<div style="background:#f5f8fd;border:1px solid #e2eaf5;'
                'border-radius:8px;padding:8px 10px;margin:5px 0">'
                f'<p style="margin:0 0 4px;color:#3159c9;font-weight:700">[Source {view.number}] '
                f'<span dir="auto">{html.escape(view.name)}</span></p>'
                f'<p style="margin:0 0 5px;color:#64748b;font-size:11px">{html.escape(view.location)}'
                f' · similarity {view.score:.3f}</p>'
                f'<p dir="{source_dir}" style="text-align:{source_align};margin:0;color:#475569;line-height:1.6">'
                f'{html.escape(view.excerpt)}</p>'
                '</div>'
            )
    return block + '<hr style="color:#e8edf5">'


class Transcript:
    """The conversation as stored data, so it can be drawn again with other settings."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, str, Optional[Answer]]] = []

    def add(self, role: str, text: str, answer: Optional[Answer] = None) -> None:
        self.entries.append((role, text, answer))

    def clear(self) -> None:
        self.entries.clear()

    def html(self, show_sources: bool) -> str:
        return "".join(message_html(role, text, answer, show_sources) for role, text, answer in self.entries)
