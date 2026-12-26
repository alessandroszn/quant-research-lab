"""The words of the text cells: how a recorded text is shown in a language (design note 22.17).

The runs write their texts once, in English or as short codes (``filtered_historical``, "not
recovered", "hedged at 20 %, every 5 days"). The files keep them; this module gives the words to
show. It computes nothing, and a text it does not know is shown as recorded.

- **Codes** have their words in both languages, for one column (:data:`CODES`) or for every one
  (:data:`SHARED`).
- **Names** typed in a config (``least_risk``) read as words; they are never translated
  (:data:`NAME_COLUMNS`).
- **Phrases** are whole sentences with places for what changes in them, in the order of the
  English text; the Italian one uses them by number (:data:`PHRASES`):

  ========== ==================================================================
  ``{n}``    a number: its digits stay, its separators follow the language
  ``{d}``    a date or a period (``3 Sep 1929``, ``2015-01``)
  ``{name}`` a building block or another name of a config
  ``{w}``    a text with words of its own: when it has none, the phrase does not fit
  ``{any}``  anything, as recorded (a file's name, an index's name)
  ========== ==================================================================

  The English text is the recorded one, except where that is not made of words
  (:data:`ENGLISH`).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from qrlab.blocks import CATALOGUE
from qrlab.experiments.labels._cell_words import (
    CODES,
    ENGLISH,
    NAME_COLUMNS,
    NAMED,
    PHRASES,
    SHARED,
)
from qrlab.reporting.formatting import Language, readable_name
from qrlab.reporting.messages import is_known, translate

__all__ = ["ITALIAN_MONTHS", "cell_words", "is_known_cell", "italian_date"]

ITALIAN_MONTHS = (
    "gen",
    "feb",
    "mar",
    "apr",
    "mag",
    "giu",
    "lug",
    "ago",
    "set",
    "ott",
    "nov",
    "dic",
)
"""The short names of the months."""
_LONG_MONTHS = (
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre",
    "ottobre", "novembre", "dicembre",
)  # fmt: skip
_ENGLISH_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)  # fmt: skip

_NUMBER = r"[+\-\N{MINUS SIGN}]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?|[+-]?inf|nan"
_MONTH = "|".join(f"{m}|{m[:3]}" for m in _ENGLISH_MONTHS)
_DATE = rf"\d{{4}}(?:-\d{{2}}){{0,2}}|(?:\d{{1,2}} )?(?:{_MONTH})(?: \d{{4}})?"
_MARKERS = {"n": _NUMBER, "d": _DATE, "name": r"[^\s,;()]+", "w": r".+?", "any": r".+?"}
_MARKER = re.compile(r"\{(n|d|name|w|any)\}")
_CODE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)*")


@dataclass(frozen=True)
class _Phrase:
    pattern: re.Pattern[str]
    markers: tuple[str, ...]
    en: str
    it: str


def _phrase(en: str, it: str) -> _Phrase:
    parts = _MARKER.split(en)
    pattern = "".join(
        re.escape(part) if i % 2 == 0 else f"({_MARKERS[part]})" for i, part in enumerate(parts)
    )
    markers = tuple(parts[1::2])
    count = iter(range(len(markers)))
    numbered = ENGLISH.get(en) or _MARKER.sub(lambda _found: f"{{{next(count)}}}", en)
    return _Phrase(re.compile(pattern, re.DOTALL), markers, numbered, it)


_COMPILED = tuple(_phrase(en, it) for en, it in PHRASES)


def italian_date(text: str) -> str:
    """Return ``3 Sep 1929`` as ``3 set 1929``; a date in digits stays."""

    def month(found: re.Match[str]) -> str:
        n = next(i for i, m in enumerate(_ENGLISH_MONTHS) if found[0] in (m, m[:3]))
        long = len(found[0]) > 3  # "May" is both: read as the short one
        return _LONG_MONTHS[n] if long else ITALIAN_MONTHS[n]

    return re.sub(rf"\b({_MONTH})\b", month, text)


def _number(text: str, italian: bool) -> str:
    return text.translate(str.maketrans(",.", ".,")) if italian else text


def _name(text: str, italian: bool) -> str:
    """Return a block's name, or a config's name as words; a source's own name stays."""
    item = CATALOGUE.get(text)
    if item is not None:
        return item.name_it if italian else item.name_en
    if text in NAMED:
        return NAMED[text][italian]
    return readable_name(text) if _CODE.fullmatch(text) and text == text.lower() else text


def _fill(phrase: _Phrase, found: re.Match[str], say: Callable[[str], str | None],
          italian: bool) -> str | None:  # fmt: skip
    values = []
    for marker, text in zip(phrase.markers, found.groups(), strict=True):
        if marker == "n":
            values.append(_number(text, italian))
        elif marker == "d":
            values.append(italian_date(text) if italian else text)
        elif marker == "name":
            values.append(_name(text, italian))
        elif marker == "w":
            words = say(text)
            if words is None:  # never half translated
                return None
            values.append(words)
        else:
            values.append(text)
    return (phrase.it if italian else phrase.en).format(*values)


def _keys(kind: str, table: str, column: str) -> tuple[str, ...]:
    return (f"{kind}.{table}.{column}", f"{kind}.{column}", column)


@lru_cache(maxsize=16384)  # a table repeats its texts, and asks twice for each
def _known(kind: str, table: str, column: str, text: str, italian: bool) -> str | None:
    """Return the words of ``text`` in this column, or ``None`` when it has none."""
    keys = _keys(kind, table, column)
    for key in keys:
        if text in CODES.get(key, {}):
            return CODES[key][text][italian]
    if _CODE.fullmatch(text) and any(key in NAME_COLUMNS for key in keys):
        return _name(text, italian)
    if text in SHARED:
        return SHARED[text][italian]

    def say(part: str) -> str | None:
        return _known(kind, table, column, part, italian)

    for phrase in _COMPILED:
        found = phrase.pattern.fullmatch(text)
        if found is not None and (said := _fill(phrase, found, say, italian)) is not None:
            return said
    if is_known(text):  # a message of the portfolio report
        return translate(text, Language.IT if italian else Language.EN)
    for mark in ("; ", ", "):  # a list, when every part has its words
        parts = [say(part) for part in text.split(mark)] if mark in text else []
        if parts and all(part is not None for part in parts):
            return mark.join(part for part in parts if part is not None)
    return None


def cell_words(kind: str, table: str, column: str, text: str, language: str) -> str:
    """Return a recorded text in the words of ``language``.

    Parameters
    ----------
    kind, table, column
        Where the text was written: a code can mean different things in different tables. A
        scalar has the table ``"scalars"`` and its name as the column.
    text
        The text as recorded.
    language
        ``"it"`` or ``"en"``.

    Returns
    -------
    str
        The words; the text as recorded when it is not known. It is never guessed.
    """
    said = _known(kind, table, column, text, language == "it")
    return text if said is None else said


def is_known_cell(kind: str, table: str, column: str, text: str) -> bool:
    """Return whether a text has words of its own (or is a name, in a column of names)."""
    return _known(kind, table, column, text, True) is not None
