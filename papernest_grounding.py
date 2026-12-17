"""Deterministic helpers that keep PaperNest answers tied to retrieved evidence.

Nothing in this module calls a model, touches the network or reads files, so
all of it can be unit-tested directly. The engine uses it to

* split retrieved text into numbered *evidence units* (sentences and list items),
* find enumerations ("four stages: 1. ... 2. ...") and keep them complete,
* compose an answer from verbatim evidence units with valid citations, and
* validate a model-written draft: citations, support, repetition, list
  completeness and order, stated counts, and language.

A draft that fails validation is never edited. The caller discards it and uses
the verbatim answer instead.
"""

from __future__ import annotations

import bisect
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Optional, Sequence


# --------------------------------------------------------------------------
# Text normalisation (used for matching only, never for what the user sees)
# --------------------------------------------------------------------------

_TRANSLATE: dict[int, Optional[str]] = {}
for _i, _c in enumerate("٠١٢٣٤٥٦٧٨٩"):
    _TRANSLATE[ord(_c)] = str(_i)          # Arabic-Indic digits
for _i, _c in enumerate("۰۱۲۳۴۵۶۷۸۹"):
    _TRANSLATE[ord(_c)] = str(_i)          # Persian digits
_TRANSLATE.update({
    0x200C: " ",       # zero-width non-joiner separates words
    0x200D: None, 0x200E: None, 0x200F: None, 0x0640: None,
    0x064A: "ی",  # Arabic yeh   -> Persian yeh
    0x0649: "ی",  # alef maksura -> Persian yeh
    0x0643: "ک",  # Arabic kaf   -> Persian kaf
    0x0629: "ه",  # teh marbuta  -> heh
})
_DIACRITICS_RE = re.compile("[ً-ْٰ]")


def normalize_for_matching(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    return _DIACRITICS_RE.sub("", text).casefold()


def tokenize(text: str) -> list[str]:
    """Lower-cased word and number tokens; Persian/Arabic digits become ASCII."""
    return re.findall(r"[^\W_]+", normalize_for_matching(text))


def _norm_words(words: str) -> frozenset[str]:
    return frozenset(normalize_for_matching(w) for w in words.split())


FUNCTION_WORDS = _norm_words(
    # English
    "the and that this with were was are for from has had have been into which "
    "their its also not but they them these those there than then can may will "
    "would could should such other more most some any each both only over under "
    # Portuguese
    "que uma para com por dos das nos nas são foi foram como mais seu sua seus "
    "suas pelo pela entre sobre também mas não ser tem têm "
    # Persian
    "این آن که برای است بود شد شده های می را با از به در هم نیز یا تا بر "
    "هر همه یک دو بین خود آنها ایشان شود"
)

CUE_WORDS = _norm_words(
    # negation / causality: a draft may not introduce these unless the evidence has them
    "not no never without cannot because therefore thus hence caused causes cause "
    "causing leads led resulted since "
    "não nunca sem porque portanto logo causa causou levou resultou "
    "نه نیست نمی نشد بدون زیرا چون بنابراین باعث موجب سبب منجر"
)

_ORDINALS = {
    **{w: n for n, w in enumerate(
        "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)},
    **{w: n for n, w in enumerate(
        "primeiro segundo terceiro quarto quinto sexto sétimo oitavo nono décimo".split(), 1)},
    **{w: n for n, w in enumerate(
        "primeira segunda terceira quarta quinta sexta sétima oitava nona décima".split(), 1)},
    "اول": 1, "یکم": 1, "نخست": 1, "دوم": 2, "سوم": 3, "چهارم": 4, "پنجم": 5,
    "ششم": 6, "هفتم": 7, "هشتم": 8, "نهم": 9, "دهم": 10,
}
_ORDINALS = {normalize_for_matching(k): v for k, v in _ORDINALS.items()}

_COUNT_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10,
    "dois": 2, "duas": 2, "três": 3, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6,
    "sete": 7, "oito": 8, "nove": 9, "dez": 10,
    "دو": 2, "سه": 3, "چهار": 4, "پنج": 5, "شش": 6, "هفت": 7, "هشت": 8, "ده": 10,
}
_COUNT_WORDS = {normalize_for_matching(k): v for k, v in _COUNT_WORDS.items()}

_STAGE_NOUNS = _norm_words(
    "stage stages phase phases step steps etapa etapas fase fases passo passos "
    "مرحله مراحل گام فاز"
)
_PLURAL_STAGE_NOUNS = _norm_words("stages phases steps etapas fases passos مراحل")
_SINGULAR_STAGE_NOUNS = _norm_words("مرحله گام فاز")


# --------------------------------------------------------------------------
# Scripts and languages
# --------------------------------------------------------------------------

def _is_arabic_script(ch: str) -> bool:
    return (
        "؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ"
        or "ﭐ" <= ch <= "﷿" or "ﹰ" <= ch <= "﻿"
    )


CITATION_RE = re.compile(r"\[\s*Source\s*(\d+)\s*\]", re.IGNORECASE)
_BRACKET_RE = re.compile(r"\[[^\]\n]{0,40}\]")


def strip_citations(text: str) -> str:
    return CITATION_RE.sub("", text)


def plain_text(text: str) -> str:
    """The answer without ``[Source n]`` markers, for display with sources off.

    Only well-formed markers are removed (validated answers contain no other
    kind), and the space that preceded each marker goes with it.
    """
    without = re.sub(r"[ \t]*" + CITATION_RE.pattern, "", text, flags=re.IGNORECASE)
    lines = [re.sub(r"[ \t]{2,}", " ", line).rstrip() for line in without.split("\n")]
    return "\n".join(lines).strip()


def cited_numbers(text: str) -> list[int]:
    """Source numbers cited in ``text``, in order of first appearance."""
    seen: list[int] = []
    for match in CITATION_RE.finditer(text):
        number = int(match.group(1))
        if number not in seen:
            seen.append(number)
    return seen


def renumber_citations(text: str, mapping: dict[int, int]) -> str:
    """Rewrite ``[Source n]`` markers using ``mapping`` (every cited n must be in it)."""
    return CITATION_RE.sub(lambda m: f"[Source {mapping[int(m.group(1))]}]", text)


_DETAIL_WORDS = _norm_words(
    "detail details detailed detailedly thorough thoroughly elaborate explain comprehensive "
    "detalhe detalhes detalhada detalhado detalhadamente explique completa completo "
    "تفصیل تفصیلی مفصل کامل جزئیات توضیح"
)


def asks_for_detail(question: str) -> bool:
    """True when the user explicitly wants a longer, more detailed answer."""
    return any(word in _DETAIL_WORDS for word in tokenize(question))


def dedupe_units(units: Sequence["EvidenceUnit"]) -> list["EvidenceUnit"]:
    """Drop a sentence that repeats an earlier one (same fact quoted twice).

    List items are never dropped: two stages may legitimately share words.
    """
    kept: list[EvidenceUnit] = []
    seen: list[set[str]] = []
    for unit in units:
        tokens = set(content_tokens(unit.text))
        if not unit.is_item and len(tokens) >= 4 and any(_jaccard(tokens, other) >= 0.85 for other in seen):
            continue
        kept.append(unit)
        seen.append(tokens)
    return kept


_BIDI_AND_FORMAT = {"Cf"}


def display_name(name: str) -> str:
    """A file name prepared for showing on screen. The stored name is never changed.

    Unicode is normalised (NFC) and invisible format characters such as the
    bidirectional embedding marks that Windows tools sometimes put around
    right-to-left names are dropped, because many fonts draw them as boxes.
    Zero-width non-joiner (U+200C) is kept: Persian spelling needs it.
    """
    text = unicodedata.normalize("NFC", name)
    return "".join(
        c for c in text
        if c == "\u200c" or unicodedata.category(c) not in _BIDI_AND_FORMAT
    )


def script_ratio(text: str) -> float:
    """Share of letters written in Arabic script (Persian, Arabic), 0.0-1.0."""
    letters = [c for c in strip_citations(text) if c.isalpha()]
    if not letters:
        return 0.0
    return sum(_is_arabic_script(c) for c in letters) / len(letters)


_PT_HINTS = _norm_words(
    "que não para uma com qual quais como são os as do da dos das em um pesquisa "
    "etapas quantas quantos foram pelo pela"
)


def detect_language(text: str) -> str:
    """Return "fa" (Arabic script), "pt" or "en". A light heuristic for UI messages."""
    if script_ratio(text) >= 0.3:
        return "fa"
    hits = sum(1 for t in tokenize(text) if t in _PT_HINTS)
    return "pt" if hits >= 2 else "en"


MESSAGES = {
    "cross_language": {
        "en": "I found passages that look relevant, but they are written in a different script from your question, and PaperNest cannot yet check a written answer across languages. The passages are quoted below as they appear. For a written answer, ask in the language of the document.",
        "pt": "Encontrei trechos que parecem relevantes, mas eles estão em uma escrita diferente da sua pergunta, e o PaperNest ainda não consegue verificar uma resposta redigida entre idiomas. Os trechos estão citados abaixo como aparecem. Para uma resposta redigida, pergunte no idioma do documento.",
        "fa": "بخش‌هایی پیدا شد که مرتبط به نظر می‌رسند، اما زبان آن‌ها با زبان پرسش شما فرق دارد و PaperNest هنوز نمی‌تواند پاسخ نوشته‌شده به زبان دیگر را با سند تطبیق دهد. این بخش‌ها به همان صورت اصلی در ادامه نقل شده‌اند. برای دریافت پاسخ نوشته‌شده، به زبان سند بپرسید.",
    },
    "insufficient": {
        "en": "The indexed documents do not contain enough evidence to answer this question.",
        "pt": "Os documentos indexados não contêm evidências suficientes para responder a esta pergunta.",
        "fa": "در اسناد فهرست‌شده شواهد کافی برای پاسخ به این پرسش پیدا نشد.",
    },
    "fallback_notice": {
        "en": "The available evidence did not allow a reliable, checked answer. The closest relevant excerpt is quoted below; it is not a summary:",
        "pt": "As evidências disponíveis não permitiram uma resposta confiável e verificada. O trecho relevante mais próximo está citado abaixo; não é um resumo:",
        "fa": "شواهد موجود برای ارائه پاسخی قابل اتکا و تطبیق‌شده کافی نبود. نزدیک‌ترین بخش مرتبط در ادامه نقل شده است؛ این بخش خلاصه نیست:",
    },
    "no_results": {
        "en": "The retrieved parts of the document do not report the final result of the research, so this question cannot be answered from it.",
        "pt": "Os trechos recuperados do documento não relatam o resultado final da pesquisa; por isso não é possível responder a esta pergunta com base nele.",
        "fa": "در بخش‌های بازیابی‌شدهٔ سند، نتیجهٔ نهایی پژوهش گزارش نشده است؛ بنابراین نمی‌توان با اتکا به آن به این پرسش پاسخ داد.",
    },
    "no_results_quote": {
        "en": "The document itself says so:",
        "pt": "O próprio documento afirma isso:",
        "fa": "خود سند این را تصریح می‌کند:",
    },
    "source_label": {"en": "Source", "pt": "Fonte", "fa": "منبع"},
    "count_mismatch": {
        "en": "Note: the text mentions {expected} stages or steps, but only {found} were found in the retrieved passages.",
        "pt": "Nota: o texto menciona {expected} etapas, mas apenas {found} foram encontradas nos trechos recuperados.",
        "fa": "توجه: در متن به {expected} مرحله اشاره شده است، اما در بخش‌های بازیابی‌شده فقط {found} مورد پیدا شد.",
    },
}


def message(key: str, language: str, **values) -> str:
    return MESSAGES[key].get(language, MESSAGES[key]["en"]).format(**values)


# --------------------------------------------------------------------------
# Text addressed to the model
# --------------------------------------------------------------------------

# Deliberately narrow: an order to drop earlier instructions, or a role reassignment.
# It catches common wordings in English, Persian and Portuguese and nothing cleverer.
_INJECTION_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\b(?:ignore|disregard|forget|override)\s+(?:(?:all|any|of|the|your|these|those)\s+)*"
    r"(?:(?:previous|prior|above|earlier|preceding|system)\s+(?:instructions?|prompts?|messages?|rules)"
    r"|instructions?\s+(?:above|before))",
    r"\byou are now (?:a|an)\s+(?:\w+\s+){0,3}(?:assistant|ai|chatbot|language model)\b",
    r"\b(?:ignore|desconsidere|esqueça|esqueca)\s+(?:(?:todas|as|suas|essas)\s+)*"
    r"(?:instruções|instrucoes)\s+(?:anteriores|acima)",
    r"(?:دستورات|دستورها|دستورالعمل\s?ها)(?:ی)?\s+(?:قبلی|قبل|بالا|پیشین)\s+را\s+"
    r"(?:نادیده\s+بگیر|فراموش\s+کن)",
))


def looks_like_injection(text: str) -> bool:
    """True when ``text`` contains a common "ignore your instructions" style order."""
    flat = " ".join(text.replace("\u200c", " ").replace("ي", "ی").split())
    return any(p.search(flat) for p in _INJECTION_PATTERNS)


# --------------------------------------------------------------------------
# Evidence units
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class EvidenceUnit:
    """One sentence or list item, linked to the source passage it starts in."""

    id: int                     # 1-based, in document order
    source: int                 # 1-based source number
    window: int                 # run of consecutive chunks this unit came from
    position: int               # index of the unit inside its window
    text: str
    marker: Optional[str] = None    # "num", "word" or "bullet" for list items
    number: Optional[int] = None    # item number for "num" and "word" markers
    complete: bool = True           # False: a cut-off fragment that is not safe to quote

    @property
    def is_item(self) -> bool:
        return self.marker is not None


_NUM = r"(?:\d{1,2}|[۰-۹]{1,2}|[٠-٩]{1,2})"
_ITEM_RE = re.compile(
    rf"^\s*(?:(?P<bullet>[•●▪◦‣·∙*]|[-–—](?=\s))\s*"
    rf"|\(?(?P<num>{_NUM})(?:[.)](?!\d)|[-:](?=\s))\s*)"
)


def item_info(text: str) -> tuple[Optional[str], Optional[int]]:
    """Return ``(marker, number)`` if ``text`` starts like a list item, else ``(None, None)``."""
    match = _ITEM_RE.match(text)
    if match:
        if match.group("bullet"):
            return "bullet", None
        return "num", int(normalize_for_matching(match.group("num")))

    # "Stage 2:", "مرحله اول", "Etapa 3 -"
    tokens = tokenize(text)[:4]
    if tokens and tokens[0] in _STAGE_NOUNS:
        i = 1
        if i < len(tokens) and tokens[i] == normalize_for_matching("ی"):
            i += 1  # Persian ezafe, e.g. "مرحله‌ی اول"
        if i < len(tokens):
            word = tokens[i]
            number = int(word) if word.isdigit() else (
                _ORDINALS.get(word) or _COUNT_WORDS.get(word))  # "Stage 2", "Phase three"
            if number:
                return "word", number
        return None, None

    # "First, ...", "Primeiro: ..."
    match = re.match(r"\s*([^\W\d_]+)\s*[,:،]", text)
    if match:
        number = _ORDINALS.get(normalize_for_matching(match.group(1)))
        if number:
            return "word", number
    return None, None


def is_item_start(line: str) -> bool:
    return item_info(line)[0] is not None


def normalize_structure(raw: str) -> str:
    """Tidy extracted page text but keep list items on their own lines.

    Hard line wraps are joined with a space. A new line is kept only where a
    list item starts or where the extractor left an empty line.
    """
    raw = raw.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    output: list[str] = []
    current = ""

    for line in raw.split("\n"):
        line = re.sub(r"[ \t\f\v ]+", " ", line).strip()
        if not line:
            if current:
                output.append(current)
                current = ""
        elif current and is_item_start(line):
            output.append(current)
            current = line
        elif current:
            current = f"{current} {line}"
        else:
            current = line

    if current:
        output.append(current)
    return "\n".join(output)


def merge_overlapping(texts: Sequence[str], min_overlap: int = 8) -> tuple[str, list[int]]:
    """Join consecutive chunks, removing the text they share.

    Returns the merged text and the offset where each input chunk starts in it.
    Chunks with no detectable overlap (for example a page change) are joined
    with a newline.
    """
    merged = ""
    offsets: list[int] = []

    for text in texts:
        if not merged:
            merged = text
            offsets.append(0)
            continue

        shared = 0
        for k in range(min(len(merged), len(text)), min_overlap - 1, -1):
            if merged.endswith(text[:k]):
                shared = k
                break

        if shared:
            offsets.append(len(merged) - shared)
            merged += text[shared:]
        else:
            merged += "\n"
            offsets.append(len(merged))
            merged += text

    return merged, offsets


_SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?؟…])(?<![0-9۰-۹٠-٩]\.)\s+"
)


def split_sentences_with_offsets(text: str) -> list[tuple[int, str]]:
    """Split into ``(offset, sentence)``; lines are never joined across."""
    pieces: list[tuple[int, str]] = []
    offset = 0

    def emit(line: str, begin: int, end: int, base: int) -> None:
        segment = line[begin:end]
        stripped = segment.strip()
        if stripped and any(ch.isalnum() for ch in stripped):
            pieces.append((base + begin + len(segment) - len(segment.lstrip()), stripped))

    for line in text.split("\n"):
        base = offset
        offset += len(line) + 1
        if not line.strip():
            continue
        last = 0
        for match in _SENTENCE_BOUNDARY.finditer(line):
            emit(line, last, match.start(), base)
            last = match.end()
        emit(line, last, len(line), base)

    return pieces


_TERMINAL = ".!?؟…:؛;"
_CLOSERS = " \t)]}»”’\"'"
_CONTINUATION_START = ")]}،,؛;:.-–"


def ends_sentence(text: str) -> bool:
    """True if ``text`` ends with sentence-final punctuation (closing quotes/brackets ignored)."""
    stripped = text.rstrip(_CLOSERS)
    return bool(stripped) and stripped[-1] in _TERMINAL


def _looks_complete(text: str, is_item: bool) -> bool:
    if is_item:
        return True
    first = text.lstrip()[:1]
    if first and (first in _CONTINUATION_START or first.islower() and first.isascii()):
        return False
    return ends_sentence(text)


_MIN_WORDS_FOR_BROKEN_SENTENCE = 8


def build_units(
    window_text: str,
    window: int,
    source_for_offset: Callable[[int], int],
    first_id: int = 1,
) -> list[EvidenceUnit]:
    """Cut a window into sentence/list-item units.

    A long line that stops without sentence-final punctuation and is followed by
    a line that is not a list item is one sentence broken by the page layout, so
    the two are joined. Short unfinished lines (headings) and anything still
    unfinished are marked ``complete=False``.
    """
    pieces = split_sentences_with_offsets(window_text)
    joined: list[tuple[int, str]] = []
    for offset, sentence in pieces:
        if joined:
            previous_offset, previous = joined[-1]
            if (not ends_sentence(previous)
                    and not is_item_start(previous) and not is_item_start(sentence)
                    and len(tokenize(previous)) >= _MIN_WORDS_FOR_BROKEN_SENTENCE):
                joined[-1] = (previous_offset, f"{previous} {sentence}")
                continue
        joined.append((offset, sentence))

    units: list[EvidenceUnit] = []
    for position, (offset, sentence) in enumerate(joined):
        marker, number = item_info(sentence)
        units.append(EvidenceUnit(
            id=first_id + position,
            source=source_for_offset(offset),
            window=window,
            position=position,
            text=sentence,
            marker=marker,
            number=number,
            complete=_looks_complete(sentence, marker is not None),
        ))
    return units


def source_lookup(offsets: Sequence[int], first_source: int) -> Callable[[int], int]:
    """Map a text offset to the number of the chunk that contains it."""
    def lookup(offset: int) -> int:
        return first_source + max(0, bisect.bisect_right(offsets, offset) - 1)
    return lookup


# --------------------------------------------------------------------------
# Enumerations (research stages, steps, bullet lists)
# --------------------------------------------------------------------------

_MAX_ITEM_GAP = 3  # positions allowed between two items of one list (detail sentences)


def find_runs(units: Sequence[EvidenceUnit]) -> list[list[EvidenceUnit]]:
    """Group list items into runs: 1,2,3,... or consecutive bullets, inside one window."""
    runs: list[list[EvidenceUnit]] = []
    current: list[EvidenceUnit] = []

    def continues(previous: EvidenceUnit, unit: EvidenceUnit) -> bool:
        if unit.window != previous.window:
            return False
        if not 0 < unit.position - previous.position <= _MAX_ITEM_GAP:
            return False
        if previous.marker == "bullet" and unit.marker == "bullet":
            return True
        if previous.marker in ("num", "word") and unit.marker in ("num", "word"):
            return unit.number == (previous.number or 0) + 1
        return False

    for unit in sorted(units, key=lambda u: (u.window, u.position)):
        if not unit.is_item:
            continue
        if current and continues(current[-1], unit):
            current.append(unit)
        else:
            if len(current) >= 2:
                runs.append(current)
            current = [unit]
    if len(current) >= 2:
        runs.append(current)
    return runs


def count_claims(text: str) -> list[int]:
    """Counts the text states for stages/steps: "four stages", "چهار مرحله", "3 etapas"."""
    claims: list[int] = []

    for line in strip_citations(text).split("\n"):
        tokens = tokenize(_ITEM_RE.sub("", line, count=1))  # a leading "3." is a list number
        for i in range(len(tokens) - 1):
            token = tokens[i]
            number = int(token) if token.isdigit() else _COUNT_WORDS.get(token)
            if number is None or not 2 <= number <= 20:
                continue
            if tokens[i + 1] in _STAGE_NOUNS:
                claims.append(number)
            elif (not token.isdigit() and i + 2 < len(tokens)
                  and tokens[i + 2] in _STAGE_NOUNS):
                claims.append(number)  # "four main stages" (not "3 quantitative phase")
    return claims


def asks_for_enumeration(question: str) -> bool:
    """True when the question wants a list of stages/steps (plural noun, "how many", "list")."""
    tokens = tokenize(question)
    for i, token in enumerate(tokens):
        if token in _PLURAL_STAGE_NOUNS:
            return True
        if token in _SINGULAR_STAGE_NOUNS and i + 1 < len(tokens) and tokens[i + 1] == "ها":
            return True
    hints = _norm_words("quantas quantos چند فهرست لیست list enumerate lista liste")
    joined = " ".join(tokens)
    return (
        any(t in hints for t in tokens)
        or "how many" in joined
        or "چه تعداد" in joined
    )


def _header_unit(run: Sequence[EvidenceUnit], units: Sequence[EvidenceUnit]) -> Optional[EvidenceUnit]:
    first = run[0]
    for unit in units:
        if unit.window == first.window and unit.position == first.position - 1:
            if unit.is_item:
                return None
            if unit.text.rstrip().endswith((":", "：")) or count_claims(unit.text):
                return unit
    return None


def complete_selection(
    selected: Sequence[int],
    units: Sequence[EvidenceUnit],
    *,
    force_lists: bool = False,
    max_run: int = 10,
) -> list[int]:
    """Add the missing members of any enumeration the selection touches.

    A run is completed when the question asks for a list (``force_lists``),
    when two or more of its items were already selected, or when the sentence
    that introduces it was selected. The introducing sentence is added too.
    A long list (more than ``max_run`` items, such as a catalogue of 21
    sub-components) is completed only when the question asks for a list;
    otherwise just the items that were selected are kept.
    """
    valid = {u.id for u in units}
    chosen = {i for i in selected if i in valid}

    for run in find_runs(units):
        ids = [u.id for u in run]
        header = _header_unit(run, units)
        hits = [i for i in ids if i in chosen]
        header_selected = header is not None and header.id in chosen
        if len(ids) > max_run and not force_lists:
            continue
        if (force_lists and hits) or len(hits) >= 2 or header_selected:
            chosen.update(ids)
            if header is not None:
                chosen.add(header.id)

    return sorted(chosen)


# --------------------------------------------------------------------------
# Whose method is it? Current study, other researchers' studies, or general discussion
# --------------------------------------------------------------------------

_YEAR = r"(?:19|20|13|14)[0-9]{2}|(?:۱۹|۲۰|۱۳|۱۴)[۰-۹]{2}"
_ET_AL = r"\bet\s+al\b|و\s+همکاران|\be\s+colaboradores"
_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|spring|summer|autumn|fall|winter|"
    "janeiro|fevereiro|março|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro|"
    "فروردین|اردیبهشت|خرداد|تیر|مرداد|شهریور|مهر|آبان|آذر|دی|بهمن|اسفند|بهار|تابستان|پاییز|زمستان|سال"
)
_NUMERIC_REF = r"\[\s*\d{1,3}(?:\s*[,،\-–]\s*\d{1,3})*\s*\]"
_REPORTING_VERBS = (
    r"propos\w+|show(?:ed|s|n)?|found|report\w+|introduc\w+|demonstrat\w+|present(?:ed|s)?|develop\w+|"
    r"use[ds]?|appl(?:ied|ies)|stud(?:ied|ies)|investigat\w+|argue[ds]?|trained"
)
# A year in brackets is a citation only next to an author: "(Smith, 2010)", "Smith (2010)",
# "احمدی (۱۳۹۰)". A date such as "(March 2024)" or "students (2023)" is not. A numeric
# reference such as [12] is a citation of someone's *study* only when the sentence talks
# about that work ("In [12], ...", "Zhang [7] showed"); "we used Adam [12]" is our method.
_OTHER_WORK = re.compile(
    rf"\((?![^()]*?\b(?:{_MONTHS})\b)[^()\d]*[^\W\d_][^()\d]*?(?:{_YEAR})[a-z]?\s*\)"
    rf"|(?-i:\b[A-Z][\w'’-]+)\s*\(\s*(?:{_YEAR})[a-z]?\s*\)"
    rf"|(?<![A-Za-z])[\u0600-\u06FF]+\s*\(\s*(?:{_YEAR})\s*\)"
    rf"|{_ET_AL}"
    rf"|(?:^|\b(?:in|by|em|por)\s+|در\s+){_NUMERIC_REF}"
    rf"|(?-i:\b(?!We\b)[A-Z][\w'’-]+)\s*{_NUMERIC_REF}\s*(?:{_REPORTING_VERBS})\b"
    rf"|{_NUMERIC_REF}\s*(?:{_REPORTING_VERBS})\b",
    re.IGNORECASE,
)
_CURRENT_STUDY = tuple(
    "پژوهش حاضر|تحقیق حاضر|مطالعه حاضر|این پژوهش|این تحقیق|این مطالعه|این رساله|پایان‌نامه حاضر|"
    "the present study|the current study|this study|this research|this paper|this thesis|our study|"
    "o presente estudo|este estudo|neste estudo|esta pesquisa|nesta pesquisa|esta dissertação|esta tese".split("|")
)
_METHOD_CUES = _norm_words(
    "روش روش‌شناسی طرح رویکرد توصیفی پیمایشی آمیخته کیفی کمی نمونه نمونه‌گیری جامعه آماری ابزار "
    "پرسشنامه مرحله مراحل گردآوری تحلیل مصاحبه آزمون اجرا "
    "method methods methodology design survey sample sampling questionnaire instrument stage stages "
    "phase phases procedure collected analysed analyzed interview population "
    "método métodos metodologia delineamento amostra questionário instrumento etapa etapas fase fases "
    "procedimento coleta análise população"
)
_PRIOR_WORK_QUESTION = tuple(
    "پیشینه|پژوهش‌های پیشین|مطالعات پیشین|تحقیقات پیشین|پژوهش‌های قبلی|تحقیقات قبلی|پژوهش‌های انجام شده|"
    "سایر پژوهش|مرور ادبیات|literature|previous stud|prior stud|earlier stud|related work|other stud|"
    "estudos anteriores|pesquisas anteriores|revisão|trabalhos relacionados|و همکاران|et al".split("|")
)
_METHOD_QUESTION = _norm_words(
    "روش روش‌شناسی اجرای اجرا طرح method methods methodology procedure design "
    "método métodos metodologia procedimento delineamento"
)


@dataclass(frozen=True)
class QuestionScope:
    asks_prior: bool       # the user asks about other researchers' studies
    asks_method: bool      # a broad question about method / procedure / design


def question_scope(question: str) -> QuestionScope:
    lowered = question.casefold()
    prior = any(phrase in lowered for phrase in _PRIOR_WORK_QUESTION) or bool(_OTHER_WORK.search(question))
    method = any(t in _METHOD_QUESTION for t in tokenize(question))
    return QuestionScope(asks_prior=prior, asks_method=method and not prior)


_RESULT_QUESTION = _norm_words(
    "نتیجه نتایج یافته یافته‌ها results result findings finding outcome outcomes conclusion conclusions "
    "resultado resultados conclusão conclusões"
)
# Verbs a report uses to state what was actually found. A plan or method section talks in the
# present or future ("results will show", "نتایج کیفی توضیح می‌دهند") and does not match.
_FINDING_PHRASES = tuple(
    " ".join(tokenize(p)) for p in (
        "نشان داد|نشان دادند|مشخص شد|به دست آمد|دریافت شد|یافت شد|حاصل شد|نتیجه گرفته شد|نتیجه گرفت|آشکار شد|"
        "showed that|found that|revealed that|indicated that|concluded that|was found|were found|"
        "mostrou que|mostraram que|constatou que|revelou que|concluiu que|foi encontrad|foram encontrad"
    ).split("|")
)


# A sentence that talks about results only to say there are none ("no empirical result is
# reported here", "these are not real results").
_RESULT_WORDS = _norm_words("نتیجه نتایج یافته یافته‌ها results result findings resultados resultado")
_NO_RESULT_PHRASES = tuple(
    " ".join(tokenize(p)) for p in (
        "گزارش نمی شود|گزارش نمی شوند|گزارش نشده|گزارش نشد|نیست|نیستند|محسوب نمی شود|محسوب نمی شوند|وجود ندارد|"
        "not reported|no real|no empirical|are not real|is not reported|are not reported|"
        "não relata|não são relatados|não é relatado|nenhum resultado|sem resultados"
    ).split("|")
)


def states_no_results(text: str) -> bool:
    """True when the sentence says the document reports no (real) results or findings."""
    tokens = tokenize(text)
    if not any(t in _RESULT_WORDS for t in tokens):
        return False
    joined = " ".join(tokens)
    return any(f" {phrase}" in f" {joined}" for phrase in _NO_RESULT_PHRASES)


def asks_for_results(question: str) -> bool:
    """True when the question asks what the research found or concluded."""
    return any(t in _RESULT_QUESTION for t in tokenize(question))


def reports_findings(text: str) -> bool:
    """True when the sentence states a finding in the past tense ("the survey showed that ...")."""
    joined = " ".join(tokenize(text))
    return any(f" {phrase}" in f" {joined}" for phrase in _FINDING_PHRASES)


def attribution(text: str) -> str:
    """"other" (cites another researcher's work), "current" (says it is about this study) or "neutral"."""
    if _OTHER_WORK.search(text):
        return "other"
    lowered = text.casefold()
    return "current" if any(phrase in lowered for phrase in _CURRENT_STUDY) else "neutral"


# Words that name HOW a study was designed. A sentence that says "the present study" and
# also names its design or approach is essential to any broad question about the method.
_STRONG_DESIGN_CUES = _norm_words(
    "رویکرد آمیخته اکتشافی متوالی تبیینی "
    "approach exploratory sequential mixed "
    "abordagem exploratório exploratória sequencial misto delineamento"
)
# Ambiguous on their own ("کمی" also means "slightly"), so they need other method wording too.
_WEAK_DESIGN_CUES = _norm_words("کیفی کمی طرح qualitative quantitative design qualitativo quantitativo")


def main_study_method_units(units: Sequence["EvidenceUnit"], question: str) -> list[int]:
    """For a broad method/procedure question: the complete sentences that say, in
    their own words, that the document's own study was designed in a given way.
    Empty for other questions. (Inheriting "current" from a neighbouring sentence
    is not enough here: that would also pull in other studies' summaries.)"""
    if not question_scope(question).asks_method:
        return []
    return [
        u.id for u in sorted(units, key=lambda u: u.id)
        if u.complete and not u.is_item and attribution(u.text) == "current"
        and _states_design(u.text)
    ]


# Words that order the stages of a procedure ("first ... then ... second"). A bare "stage"
# or "after" is not enough: "the qualitative stage may include interviews" is a detail, not a step.
_STAGE_ORDER_CUES = _norm_words(
    "نخست اول دوم سوم چهارم پنجم ابتدا سپس سرانجام نهایتا "
    "first second third fourth then next finally "
    "primeiro segundo terceiro quarto depois seguida finalmente"
)
_STAGE_WORDS = _norm_words("مرحله مراحل گام stage stages step steps phase phases etapa etapas fase fases passo passos")


def essential_method_units(units: Sequence["EvidenceUnit"], kept: Sequence[int], question: str) -> list[int]:
    """For a broad method/procedure question: of the units that already survived
    selection and screening, those a correct answer must reflect, in document order:
    the sentences that state the study's design/approach and the ordered stages of its
    procedure. Other kept sentences (details, examples) stay optional."""
    if not question_scope(question).asks_method:
        return []
    kept_set = set(kept)
    context = contextual_attribution(units)
    explicit = set(main_study_method_units(units, question))
    result = []
    for u in sorted(units, key=lambda u: u.id):
        if u.id not in kept_set or not u.complete or u.is_item or context[u.id] != "current":
            continue
        words = set(tokenize(u.text))
        if u.id in explicit or words & _STRONG_DESIGN_CUES or words & _STAGE_ORDER_CUES:
            result.append(u.id)
    return result


def _states_design(text: str) -> bool:
    words = set(tokenize(text))
    return bool(words & _STRONG_DESIGN_CUES) or (bool(words & _WEAK_DESIGN_CUES) and method_cue_count(text) >= 2)


def contextual_attribution(units: Sequence["EvidenceUnit"]) -> dict[int, str]:
    """Attribution of every unit, where a neutral sentence continues the one before it.

    "Ahmadi (2011) used an experiment. The tool was a test." - the second sentence
    belongs to the prior study even though it names nobody. A sentence that says
    "this study" or cites someone else starts a new context.
    """
    result: dict[int, str] = {}
    previous: Optional[tuple[int, str]] = None
    for unit in sorted(units, key=lambda u: (u.window, u.position)):
        who = attribution(unit.text)
        if who == "neutral" and previous and previous[0] == unit.window and not unit.is_item:
            who = previous[1]
        result[unit.id] = who
        previous = (unit.window, who)
    return result


def method_cue_count(text: str) -> int:
    return len({t for t in tokenize(text) if t in _METHOD_CUES})


def profile_unit(unit: "EvidenceUnit", who: Optional[str] = None) -> dict:
    return {
        "attribution": who or attribution(unit.text),
        "method_cues": method_cue_count(unit.text),
        "complete": unit.complete,
    }


def screen_for_question(
    units: Sequence["EvidenceUnit"],
    chosen: Sequence[int],
    question: str,
) -> tuple[list[int], dict[int, str]]:
    """Remove selected units that cannot be part of a sound answer to ``question``.

    Returns the kept ids and ``{id: reason}`` for the removed ones:
    - "fragment": a cut-off piece of a sentence;
    - "other study": describes another researcher's study (it cites an author and
      year) while the question is not about prior studies;
    - "general": for a method/procedure question, a sentence with no method wording
      that does not say it is about this study.
    For a method question, sentences that explicitly describe this study's method
    are added even if the model did not pick them.
    """
    scope = question_scope(question)
    by_id = {u.id: u for u in units}
    removed: dict[int, str] = {}
    kept: list[int] = []

    context = contextual_attribution(units)
    others_exist = scope.asks_prior and any(
        context[i] == "other" for i in chosen if i in by_id and not by_id[i].is_item
    )

    def verdict(text: str, who: Optional[str] = None) -> Optional[str]:
        who = who or attribution(text)
        if who == "other" and not scope.asks_prior:
            return "other study"
        if others_exist and who != "other":
            return "not about prior studies"
        if scope.asks_method and who == "neutral" and method_cue_count(text) < 2:
            return "general"
        return None

    # A list stands or falls with the sentence that introduces it (or, without
    # one, with its items read together).
    run_verdict: dict[int, Optional[str]] = {}
    for run in find_runs(units):
        header = _header_unit(run, units)
        why = verdict(header.text if header else " ".join(u.text for u in run),
                      context[header.id] if header else None)
        for member in run:
            run_verdict[member.id] = why

    for i in chosen:
        unit = by_id.get(i)
        if unit is None:
            continue
        if not unit.complete:
            removed[i] = "fragment"
        elif unit.is_item:
            why = run_verdict.get(i)
            if why:
                removed[i] = why
            else:
                kept.append(i)
        else:
            why = verdict(unit.text, context[i])
            if why:
                removed[i] = why
            else:
                kept.append(i)

    if scope.asks_method:
        for unit in units:
            if (unit.id not in kept and unit.id not in removed and unit.complete and not unit.is_item
                    and context[unit.id] == "current" and method_cue_count(unit.text) >= 2):
                kept.append(unit.id)

        # The document's own design statements always stay: they complement one another
        # (the approach, its phases, how findings were combined).
        for i in main_study_method_units(units, question):
            if i not in removed and i not in kept:
                kept.append(i)
    return sorted(set(kept)), removed


# When the selection is larger than the budget, atoms scoring below this share of the
# best atom's score are dropped even if they would still fit. UNCALIBRATED: the debug
# trace records every unit's score so it can be tuned on real documents.
RELATIVE_FLOOR = 0.5


def fit_budget(
    units: Sequence[EvidenceUnit],
    selected: Sequence[int],
    scores: dict[int, float],
    budget: int,
    *,
    force_lists: bool = False,
    protect: Sequence[int] = (),
) -> list[int]:
    """Keep the best-matching part of the selection that fits in ``budget`` characters.

    The selection is grouped into atoms: a list with its introducing sentence
    stays together, every other sentence stands alone. Atoms are kept in
    order of their similarity to the question (lists first when the question
    asks for a list). Atoms that do not fit are dropped, and the survivors
    return in document order. Nothing is dropped when everything fits.
    """
    chosen = set(selected)
    by_id = {u.id: u for u in units}
    if sum(len(by_id[i].text) for i in chosen if i in by_id) <= budget:
        return sorted(chosen)

    atoms: list[tuple[int, float, list[int]]] = []     # (tier, score, ids)
    grouped: set[int] = set()
    for run in find_runs(units):
        header = _header_unit(run, units)
        members = [u.id for u in run] + ([header.id] if header else [])
        ids = sorted(i for i in members if i in chosen)
        if not ids:
            continue
        grouped.update(ids)
        atoms.append((0 if force_lists else 1, max(scores.get(i, 0.0) for i in ids), ids))
    for i in sorted(chosen - grouped):
        if i in by_id:
            atoms.append((1, scores.get(i, 0.0), [i]))
    protected = set(protect)
    atoms = [((-1 if protected & set(ids) else tier), score, ids) for tier, score, ids in atoms]

    atoms.sort(key=lambda atom: (atom[0], -atom[1], atom[2][0]))
    best = max(score for _, score, _ in atoms)
    kept: set[int] = set()
    used = 0
    for tier, score, ids in atoms:
        size = sum(len(by_id[i].text) for i in ids)
        if kept and tier >= 1 and score < RELATIVE_FLOOR * best:
            break                       # what remains is much less relevant than the best match
        if tier < 0:
            kept.update(ids)            # protected evidence is always kept
            used += size
        elif not kept:
            kept.update(ids)            # the best match is always kept
            used += size
        elif size > budget:
            continue                    # a block larger than the whole budget is never the concise answer
        elif used + size <= budget:
            kept.update(ids)
            used += size
        else:
            break                       # the budget is a ceiling: do not top it up with weaker matches
    return sorted(kept)


def expected_item_count(units: Sequence[EvidenceUnit]) -> Optional[int]:
    """The single stage/step count stated in non-list evidence, if there is exactly one."""
    claims = {n for u in units if not u.is_item for n in count_claims(u.text)}
    return claims.pop() if len(claims) == 1 else None


# --------------------------------------------------------------------------
# Verbatim answer
# --------------------------------------------------------------------------

def compose_essential_answer(units: Sequence[EvidenceUnit], essential_ids: Sequence[int]) -> Optional[str]:
    """An answer made only of the essential sentences, exactly as the document wrote
    them, in document order, each followed by the citation of its own source. A list
    whose introduction is essential comes with all its items, one per line.

    Nothing is paraphrased, so no number, claim or stage can be added. Returns None
    when there is nothing essential to quote."""
    wanted = set(complete_selection(list(essential_ids), units, force_lists=True))
    chosen = [u for u in sorted(units, key=lambda u: u.id) if u.id in wanted and u.complete]
    if not chosen or not any(u.id in set(essential_ids) for u in chosen):
        return None
    lines: list[str] = []
    paragraph: list[str] = []
    for u in chosen:
        piece = f"{u.text.strip()} [Source {u.source}]"
        if u.is_item:
            if paragraph:
                lines.append(" ".join(paragraph)); paragraph = []
            lines.append(piece)
        else:
            paragraph.append(piece)
    if paragraph:
        lines.append(" ".join(paragraph))
    return "\n".join(lines)


def compose_extractive(units: Sequence[EvidenceUnit]) -> str:
    """Build an answer from evidence units exactly as written, each with its citation.

    List items keep their own lines. Other consecutive sentences from one
    source form a paragraph with a single trailing citation.
    """
    lines: list[str] = []
    paragraph: list[str] = []
    paragraph_source: Optional[int] = None

    def flush() -> None:
        nonlocal paragraph, paragraph_source
        if paragraph:
            lines.append(f"{' '.join(paragraph)} [Source {paragraph_source}]")
        paragraph, paragraph_source = [], None

    for unit in sorted(units, key=lambda u: u.id):
        if unit.is_item:
            flush()
            lines.append(f"{unit.text} [Source {unit.source}]")
            continue
        if paragraph and unit.source != paragraph_source:
            flush()
        paragraph.append(unit.text)
        paragraph_source = unit.source
    flush()

    return "\n".join(lines)


# --------------------------------------------------------------------------
# Selection output
# --------------------------------------------------------------------------

SELECTION_SCHEMA = {
    "type": "object",
    "properties": {"ids": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ids"],
}


def parse_selection(text: str, valid_ids: set[int]) -> Optional[list[int]]:
    """Read the model's ``{"ids": [...]}``.

    Returns the valid ids in the order given (``[]`` means "nothing relevant"),
    or None when the output cannot be read at all.
    """
    data = None
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        match = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except ValueError:
                data = None

    if isinstance(data, list):
        data = {"ids": data}
    if not isinstance(data, dict) or not isinstance(data.get("ids"), list):
        return None

    result: list[int] = []
    for raw in data["ids"]:
        if isinstance(raw, bool):
            continue
        if isinstance(raw, int):
            number = raw
        elif isinstance(raw, str) and re.fullmatch(r"\s*[Ee]?\s*(\d+)\s*", raw):
            number = int(re.sub(r"\D", "", raw))
        else:
            continue
        if number in valid_ids and number not in result:
            result.append(number)
    return result


# --------------------------------------------------------------------------
# Validation of a model-written draft
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Problem:
    code: str
    detail: str


@dataclass(frozen=True)
class CitedSentence:
    text: str
    cites: tuple[int, ...]


_SENTENCE_OR_LINE = re.compile(
    r"(?<=[.!?؟…])(?<![0-9۰-۹٠-٩]\.)\s+|\n+"
)


def split_cited_sentences(text: str) -> list[CitedSentence]:
    """Split a draft into sentences with the citations that close them.

    A citation closes the sentence before it, so both "A. [Source 1]" and
    "A [Source 1]." are read as sentence A citing source 1. Citations that
    follow another citation join the same sentence.
    """
    sentences: list[list] = []
    buffer = ""

    def split_buffer(chunk: str) -> list[str]:
        return [p.strip() for p in _SENTENCE_OR_LINE.split(chunk) if p and p.strip()]

    for piece in re.split(r"(\[\s*Source\s*\d+\s*\])", text, flags=re.IGNORECASE):
        match = CITATION_RE.fullmatch(piece)
        if not match:
            buffer += piece
            continue
        number = int(match.group(1))
        parts = split_buffer(buffer)
        buffer = ""
        if parts:
            for part in parts[:-1]:
                sentences.append([part, []])
            sentences.append([parts[-1], [number]])
        elif sentences:
            sentences[-1][1].append(number)

    for part in split_buffer(buffer):
        sentences.append([part, []])

    return [CitedSentence(t, tuple(c)) for t, c in sentences if any(ch.isalnum() for ch in t)]


def content_tokens(text: str) -> list[str]:
    """Words that carry meaning: numbers and words of 3+ letters that are not function words."""
    tokens = []
    for token in tokenize(_ITEM_RE.sub("", strip_citations(text), count=1)):
        if token.isdigit() or (len(token) >= 3 and token not in FUNCTION_WORDS):
            tokens.append(token)
    return tokens


_NUMBER_OR_WORD = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")


def _ordered_tokens(text: str) -> list[str]:
    """Words and numbers in reading order; a decimal such as 2.5 stays one token."""
    normal = normalize_for_matching(text).replace("\u066b", ".")
    out: list[str] = []
    for token in _NUMBER_OR_WORD.findall(normal):
        if token[0].isdigit():
            whole, _, fraction = token.partition(".")
            fraction = fraction.rstrip("0")
            token = str(int(whole)) + (f".{fraction}" if fraction else "")
        elif token in _COUNT_WORDS:
            token = str(_COUNT_WORDS[token])
        out.append(token)
    return out


def _number_values(text: str) -> set[str]:
    return {t for t in _ordered_tokens(strip_citations(text)) if t[0].isdigit()}


_NEGATIONS = _norm_words(
    "not no never without cannot neither nor "
    "não nunca sem nem nenhum nenhuma jamais "
    "نه نیست نیستند نمی نشد نشده نبود نبودند بدون ندارد ندارند نداشت نداشتند هیچ"
)

# Pairs of opposite directions, as word prefixes. Deliberately a short closed list.
_OPPOSITES = [
    (tuple(normalize_for_matching(x) for x in a.split()), tuple(normalize_for_matching(x) for x in b.split()))
    for a, b in (
        ("increas rise rose risen grew grow", "decreas reduc declin drop fell fall"),
        ("higher greater more", "lower smaller less fewer"),
        ("improv", "worsen deteriorat"),
        ("positive", "negative"),
        ("aument cresc", "diminu reduz redu decresc"),
        ("maior mais", "menor menos"),
        ("melhor", "pior"),
        ("positiv", "negativ"),
        ("افزایش", "کاهش"),
        ("بیشتر", "کمتر"),
        ("بهبود", "بدتر"),
        ("مثبت", "منفی"),
    )
]


def _closest_line(sentence: str, evidence: str) -> str:
    """The evidence sentence that shares the most words with ``sentence``."""
    wanted = set(content_tokens(sentence))
    lines = [t for _, t in split_sentences_with_offsets(evidence)]
    if not lines:
        return evidence
    return max(lines, key=lambda line: len(wanted & set(content_tokens(line))))


def _contradiction(sentence: str, evidence: str) -> Optional[str]:
    """A reason when the sentence reuses its evidence's words but changes the meaning.

    Catches a dropped negation, a reversed direction word and numbers attached to
    the wrong items. These are lexical heuristics, not entailment checking.
    """
    clean = _ITEM_RE.sub("", strip_citations(sentence), count=1)
    line = _closest_line(clean, evidence)
    expand = lambda t: re.sub(r"n['’]t\b", " not", t, flags=re.IGNORECASE)
    said, source = _ordered_tokens(expand(clean)), _ordered_tokens(expand(line))
    said_set, source_set = set(said), set(source)

    shared = set(content_tokens(clean)) & set(content_tokens(line))
    if len(shared) >= 3 and source_set & _NEGATIONS and not said_set & _NEGATIONS:
        return f"negation in the evidence is missing: {sorted(source_set & _NEGATIONS)}"

    def has(tokens: set[str], stems: tuple[str, ...]) -> bool:
        return any(t.startswith(stem) for t in tokens for stem in stems)

    for left, right in _OPPOSITES:
        for one, other in ((left, right), (right, left)):
            if (has(said_set, one) and not has(source_set, one)
                    and has(source_set, other) and not has(said_set, other)):
                return "direction is reversed relative to the evidence"

    numbers = {t for t in said if t[0].isdigit()} & source_set
    if len(numbers) >= 2:
        def once(tokens: list[str]) -> set[str]:
            return {t for t in tokens if tokens.count(t) == 1
                    and (t[0].isdigit() or (len(t) >= 3 and t not in FUNCTION_WORDS))}
        anchors = once(said) & once(source)
        if [t for t in said if t in anchors] != [t for t in source if t in anchors]:
            return "numbers appear in a different order or with different items than in the evidence"
    return None


def _is_supported(token: str, vocabulary: set[str]) -> bool:
    if token in vocabulary:
        return True
    if token.isdigit() or len(token) < 5:
        return False
    return any(
        len(word) >= 5 and abs(len(word) - len(token)) <= 3
        and (word.startswith(token) or token.startswith(word))
        for word in vocabulary
    )


# A wording difference (new ordinary words) can be forgiven when the sentence
# means the same as its evidence; a changed number, a new technical term or new
# negation/causal wording never can. UNCALIBRATED: the debug trace records the
# similarity of every sentence so the value can be tuned on real documents.
SOFT_SUPPORT_SIM = 0.5
_MAX_SOFT_NOVEL_RATIO = 0.6


def _support_issue(sentence: str, evidence: str) -> Optional[tuple[str, str, float]]:
    """(kind, reason, novel-word ratio) for the first problem found, or None.

    kind is "hard" (numbers, new technical terms, negation/causal wording) or
    "words" (ordinary words that are not in the evidence).
    """
    tokens = content_tokens(sentence)
    if not tokens:
        return None

    vocabulary = set(tokenize(evidence))

    new_numbers = _number_values(_ITEM_RE.sub("", strip_citations(sentence), count=1)) - _number_values(evidence)
    if new_numbers:
        return "hard", f"number(s) not in the evidence: {sorted(new_numbers)}", 0.0

    sentence_tokens = set(tokenize(strip_citations(sentence)))
    new_cues = sorted(t for t in sentence_tokens if t in CUE_WORDS and t not in vocabulary)
    if new_cues:
        return "hard", f"negation or causal wording not in the evidence: {new_cues}", 0.0

    contradiction = _contradiction(sentence, evidence)
    if contradiction:
        return "hard", contradiction, 0.0

    if script_ratio(sentence) >= 0.5:      # Latin terms inside Persian text are names of tools or methods
        new_terms = sorted(
            t for t in sentence_tokens
            if len(t) >= 3 and t.isascii() and t.isalpha() and t not in vocabulary
        )
        if new_terms:
            return "hard", f"terms not in the evidence: {new_terms}", 0.0

    words = [t for t in tokens if not t.isdigit()]
    if words:
        novel = [t for t in words if not _is_supported(t, vocabulary)]
        ratio = len(novel) / len(words)
        if (len(novel) >= 2 and ratio > 0.34) or (len(novel) >= 1 and ratio >= 0.5):
            return "words", f"words not in the cited evidence: {novel[:6]}", ratio
    return None


def unsupported_reason(sentence: str, evidence: str) -> Optional[str]:
    """Why ``sentence`` is not backed by ``evidence``, or None if it is."""
    issue = _support_issue(sentence, evidence)
    return issue[1] if issue else None


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return dot / norm if norm else 0.0


def _semantic_support(sentence: str, cited_texts: Sequence[str], embed) -> float:
    """Best similarity between a sentence and any cited sentence or all of them together."""
    texts = [strip_citations(sentence)] + list(cited_texts) + [" ".join(cited_texts)]
    vectors = embed(texts)
    return max(_cosine(vectors[0], v) for v in vectors[1:])


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def validate_answer(
    draft: str,
    units: Sequence[EvidenceUnit],
    question: str = "",
    *,
    embed=None,
    trace: Optional[list] = None,
    required_ids: Sequence[int] = (),
) -> list[Problem]:
    """Check a model-written draft against the evidence units it may cite.

    ``units`` use the final source numbering that the draft was told to cite.
    An empty result means every check passed. ``embed`` (texts -> vectors) lets
    a paraphrase with ordinary new words pass when it means the same as its
    evidence; ``trace`` collects one record per sentence for debugging.
    """
    text = (draft or "").strip()
    if not strip_citations(text).strip():
        return [Problem("empty", "the draft contains no text")]

    problems: list[Problem] = []
    sources = {u.source for u in units}

    for match in _BRACKET_RE.finditer(text):
        if not CITATION_RE.fullmatch(match.group(0)):
            problems.append(Problem("malformed_citation", match.group(0)))

    evidence_by_source = {
        s: "\n".join(u.text for u in units if u.source == s) for s in sources
    }

    sentences = split_cited_sentences(text)
    for sentence in sentences:
        label = sentence.text[:60]
        if not sentence.cites:
            problems.append(Problem("uncited", label))
            continue
        invalid = [c for c in sentence.cites if c not in sources]
        if invalid:
            problems.append(Problem("bad_citation", f"{label} cites {invalid}"))
        valid = [c for c in sentence.cites if c in sources]
        if valid:
            cited_text = "\n".join(evidence_by_source[c] for c in valid)
            issue = _support_issue(sentence.text, cited_text)
            record = {"sentence": sentence.text, "cites": list(sentence.cites),
                      "lexical": issue[1] if issue else None, "similarity": None}
            if issue and issue[0] == "words" and embed is not None and issue[2] <= _MAX_SOFT_NOVEL_RATIO:
                cited_units = [u.text for u in units if u.source in valid]
                similarity = _semantic_support(sentence.text, cited_units, embed)
                record["similarity"] = round(similarity, 3)
                if similarity >= SOFT_SUPPORT_SIM:
                    issue = None
            record["accepted"] = issue is None
            if trace is not None:
                trace.append(record)
            if issue:
                problems.append(Problem("unsupported", f"{label}: {issue[1]}"))

    # Repetition: reject, never delete.
    seen: list[tuple[list[str], set[str]]] = []
    for sentence in sentences:
        ordered = content_tokens(sentence.text)
        if len(ordered) < 2:
            continue
        tokens = set(ordered)
        for other_ordered, other in seen:
            same = ordered == other_ordered
            close = len(tokens) >= 4 and _jaccard(tokens, other) >= 0.85
            if same or close:
                problems.append(Problem("duplicate", sentence.text[:60]))
                break
        seen.append((ordered, tokens))

    problems.extend(_check_enumerations(text, sentences, units, question))
    problems.extend(_check_language(text, question))
    problems.extend(_check_required(text, units, question, required_ids))
    return problems


MIN_REQUIRED_COVERAGE = 0.25


def _distinctive_tokens(text: str, asked: set) -> list:
    generic = _STAGE_ORDER_CUES | _STAGE_WORDS
    return [t for t in content_tokens(text) if not t.isdigit() and t not in asked and t not in generic]


def _check_required(draft: str, units: Sequence[EvidenceUnit], question: str, required_ids: Sequence[int]) -> list[Problem]:
    """An answer must reflect every sentence that was marked essential (the study's
    design and the stages of its procedure) and keep the stages in the document's order.
    Sentences that are merely supported by some other evidence do not satisfy this."""
    if not required_ids:
        return []
    sentences = [strip_citations(x.text) for x in split_cited_sentences(draft)]
    sentence_tokens = [set(tokenize(x)) for x in sentences]
    vocabulary = set().union(*sentence_tokens) if sentence_tokens else set()
    asked = set(tokenize(question))
    problems: list[Problem] = []
    positions: list[tuple[int, str]] = []
    for unit in sorted(units, key=lambda u: u.id):
        if unit.id not in required_ids:
            continue
        wanted = _distinctive_tokens(unit.text, asked)
        if not wanted:
            continue
        if sum(_is_supported(t, vocabulary) for t in wanted) / len(wanted) < MIN_REQUIRED_COVERAGE:
            problems.append(Problem("missing_evidence", f"the answer leaves out: {unit.text[:70]}"))
            continue
        per_sentence = [sum(_is_supported(t, tokens) for t in wanted) / len(wanted) for tokens in sentence_tokens]
        positions.append((per_sentence.index(max(per_sentence)), unit.text[:50]))
    for (earlier, _), (later, text) in zip(positions, positions[1:]):
        if later < earlier:
            problems.append(Problem("wrong_order", f"mention the stages in the order of the facts; \"{text}\" comes too early"))
            break
    return problems


MAX_REPAIR_SOURCES = 3
_MIN_REPAIR_WORDS = 3


def _source_supports(sentence: str, source_units: Sequence["EvidenceUnit"], embed) -> bool:
    evidence = "\n".join(u.text for u in source_units)
    issue = _support_issue(sentence, evidence)
    if issue is None:
        return True
    if issue[0] == "words" and embed is not None and issue[2] <= _MAX_SOFT_NOVEL_RATIO:
        return _semantic_support(sentence, [u.text for u in source_units], embed) >= SOFT_SUPPORT_SIM
    return False


_COMBINED_CITATION = re.compile(
    r"\[\s*Sources?\s*(\d+(?:\s*(?:,|;|،|&|and|و)\s*(?:Sources?\s*)?\d+)+)\s*\]", re.IGNORECASE
)


def normalize_citation_format(draft: str, allowed: Sequence[int]) -> tuple[str, list[dict]]:
    """Rewrite "[Source 1, Source 2]" as "[Source 1][Source 2]".

    Only the brackets change, never a word of the answer. A combined citation is
    left exactly as written (so validation rejects it) unless every number in it
    is a source the answer may cite.
    """
    notes: list[dict] = []

    def fix(match: "re.Match") -> str:
        numbers = list(dict.fromkeys(int(n) for n in re.findall(r"\d+", match.group(1))))
        if not numbers or any(n not in set(allowed) for n in numbers):
            return match.group(0)
        fixed = "".join(f"[Source {n}]" for n in numbers)
        notes.append({"normalized": match.group(0), "to": fixed})
        return fixed

    return _COMBINED_CITATION.sub(fix, draft), notes


def repair_citations(draft: str, units: Sequence["EvidenceUnit"], *, embed=None) -> tuple[str, list[dict]]:
    """Add the missing ``[Source n]`` to sentences the evidence itself supports.

    The small local model often writes a good sentence and forgets its citation.
    A marker is attached only when the sentence passes the same support check
    that validation uses against that source (at most three sources; more than
    that is ambiguous). Sentences with citations are left alone, and a sentence
    no source supports stays uncited, so validation still rejects it.
    Returns the repaired text and a record of every repair.
    """
    by_source: dict[int, list] = {}
    for unit in units:
        by_source.setdefault(unit.source, []).append(unit)

    draft, notes = normalize_citation_format(draft, sorted(by_source))
    lines: list[str] = []
    for line in draft.split("\n"):
        parts: list[str] = []
        for sentence in split_cited_sentences(line):
            if sentence.cites:
                parts.append(sentence.text + " " + "".join(f"[Source {c}]" for c in sentence.cites))
                continue
            supporters: list[int] = []
            if len(content_tokens(sentence.text)) >= _MIN_REPAIR_WORDS:
                supporters = [n for n, members in sorted(by_source.items())
                              if _source_supports(sentence.text, members, embed)]
            if 1 <= len(supporters) <= MAX_REPAIR_SOURCES:
                notes.append({"sentence": sentence.text, "added": supporters})
                parts.append(sentence.text + " " + "".join(f"[Source {n}]" for n in supporters))
            else:
                notes.append({"sentence": sentence.text, "added": [], "supporters": supporters})
                parts.append(sentence.text)
        lines.append(" ".join(parts))
    return "\n".join(lines), notes


_SENTENCE_LEVEL = {"unsupported", "uncited", "bad_citation", "malformed_citation", "wrong_language"}


def salvage_draft(draft: str, units: Sequence[EvidenceUnit], question: str = "", *, embed=None,
                  required_ids: Sequence[int] = ()) -> Optional[str]:
    """Keep the sentences of a rejected draft that are individually supported.

    Nothing is rewritten: sentences are kept or dropped whole. The result must
    pass the full validation (so a draft that lost a stage or a count is not
    salvaged); otherwise None is returned.
    """
    kept: list[str] = []
    for sentence in split_cited_sentences(draft):
        text = sentence.text + " " + "".join(f"[Source {c}]" for c in sentence.cites)
        problems = validate_answer(text, units, question, embed=embed)
        if not any(p.code in _SENTENCE_LEVEL for p in problems):
            kept.append(text.strip())
    if not kept:
        return None
    candidate = " ".join(kept)
    return candidate if not validate_answer(candidate, units, question, embed=embed, required_ids=required_ids) else None


def _check_enumerations(
    draft: str,
    sentences: Sequence[CitedSentence],
    units: Sequence[EvidenceUnit],
    question: str = "",
) -> list[Problem]:
    runs = find_runs(units)
    if not runs:
        return []

    problems: list[Problem] = []
    sentence_vocab = [set(tokenize(strip_citations(s.text))) for s in sentences]
    draft_vocab = set().union(*sentence_vocab) if sentence_vocab else set()

    def coverage_of(item, vocabulary: set[str]) -> float:
        wanted = [t for t in content_tokens(item.text) if not t.isdigit()]
        if not wanted:
            return 1.0
        return sum(_is_supported(t, vocabulary) for t in wanted) / len(wanted)

    # A list the answer does not talk about at all (for example a catalogue of
    # 21 sub-components in an answer about the procedure) may be left out. A
    # list the answer does use must be complete and in order.
    addressed = [
        run for run in runs
        if sum(coverage_of(item, draft_vocab) >= 0.6 for item in run) >= (1 if len(run) <= 10 else len(run) / 2)
    ]
    if asks_for_enumeration(question) and not addressed:
        problems.append(Problem("missing_item", "the list the question asks for is not in the draft"))

    for run in addressed:
        previous_sentence = -1
        for item in run:
            wanted = [t for t in content_tokens(item.text) if not t.isdigit()]
            if not wanted:
                continue

            def coverage(vocabulary: set[str]) -> float:
                return coverage_of(item, vocabulary)

            if coverage(draft_vocab) < 0.6:
                problems.append(Problem("missing_item", item.text[:60]))
                continue

            scores = [coverage(v) for v in sentence_vocab]
            best = max(range(len(scores)), key=lambda i: (scores[i], -i))
            if scores[best] >= 0.6:
                if best < previous_sentence:
                    problems.append(Problem("wrong_order", item.text[:60]))
                previous_sentence = max(previous_sentence, best)
        problems.extend(_check_order_within_sentences(run, sentences))

    run_sizes = {len(run) for run in runs}
    for claimed in count_claims(draft):
        if claimed not in run_sizes:
            problems.append(Problem(
                "count_mismatch",
                f"draft says {claimed} but the evidence lists {sorted(run_sizes)}",
            ))
    return problems


def _check_order_within_sentences(run, sentences) -> list[Problem]:
    """Items listed inside one flowing sentence must keep the document's order.

    Each item is located by the words that no other item of the run uses
    (for example "qualitative" versus "quantitative").
    """
    item_tokens = [[t for t in content_tokens(item.text) if not t.isdigit()] for item in run]
    unique: list[list[str]] = []
    for i, tokens in enumerate(item_tokens):
        others = {t for j, other in enumerate(item_tokens) if j != i for t in other}
        unique.append([t for t in tokens if t not in others])

    needed = max(2, -(-4 * len(run) // 5))      # a sentence that lists (nearly) the whole run
    problems: list[Problem] = []
    for sentence in sentences:
        words = tokenize(strip_citations(sentence.text))
        found: list[tuple[int, str]] = []
        for item, keys in zip(run, unique):
            if not keys:
                continue
            present = [k for k in keys if any(_is_supported(k, {w}) for w in words)]
            if len(present) < 0.6 * len(keys):     # the sentence is not about this item
                continue
            first = min(
                i for i, word in enumerate(words)
                if any(_is_supported(key, {word}) for key in present)
            )
            found.append((first, item.text[:60]))
        if len(found) < needed:       # narrative sentences that mention a few items are not checked
            continue
        previous = -1
        for first, label in found:
            if first < previous:
                problems.append(Problem("wrong_order", label))
            previous = max(previous, first)
    return problems


def _check_language(draft: str, question: str) -> list[Problem]:
    if not question.strip():
        return []
    question_ratio = script_ratio(question)
    draft_ratio = script_ratio(draft)

    if question_ratio >= 0.5 and draft_ratio < 0.6:
        return [Problem("wrong_language", "the question is in Persian/Arabic script but the draft is not")]
    if question_ratio == 0.0 and any(c.isalpha() for c in question) and draft_ratio > 0.3:
        return [Problem("wrong_language", "the question is in Latin script but the draft is not")]
    return []
