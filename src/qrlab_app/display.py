"""How values look on screen in the chosen language (display only; files never change).

- Floats: six significant figures with the language's separators; NaN is ``—``, infinities
  are ``∞`` and ``-∞``.
- Integers: as they are, without grouping (counts, windows and years).
- Text, including dates inside output tables: exactly as recorded; no guessing.
- Dates and timestamps the app itself shows: the language's date format.
"""

from __future__ import annotations

import math
import numbers
from datetime import UTC, date, datetime, tzinfo

from qrlab.reporting.formatting import (
    Language,
    format_date,
    format_percent,
    format_significant,
    readable_name,
    readable_names,
    style_for,
)

__all__ = [
    "MISSING",
    "SIGNIFICANT_DIGITS",
    "cell_text",
    "date_text",
    "readable_name",
    "readable_names",
    "run_time_text",
    "set_significant_digits",
    "set_time_zone",
    "share_text",
    "significant_digits",
    "timestamp_text",
    "utc_text",
]

SIGNIFICANT_DIGITS = 6
"""Significant digits of a table's numbers unless the app's settings say otherwise."""
_DIGITS = [SIGNIFICANT_DIGITS]
_ZONE: list[tzinfo | None] = [None]
MISSING = "—"


def _language(language: str) -> Language:
    return Language(language)


def set_significant_digits(digits: int) -> None:
    """Show table numbers with ``digits`` significant digits (the app's settings)."""
    _DIGITS[0] = int(digits)


def significant_digits() -> int:
    """Return the significant digits table numbers are shown with."""
    return _DIGITS[0]


def cell_text(value: object, language: str) -> str:
    """Return the text of one table or scalar value in ``language``."""
    if value is None:
        return ""
    if isinstance(value, bool) or type(value).__name__ == "bool":  # Python or NumPy booleans
        return str(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isnan(number):
            return MISSING
        if math.isinf(number):
            return "∞" if number > 0 else "-∞"
        style = style_for(_language(language))
        return format_significant(number, _DIGITS[0], style=style)
    return str(value)


def date_text(day: date, language: str) -> str:
    """Return a date in the language's format (``12/11/2026`` or ``2026-11-12``)."""
    return format_date(day, language=_language(language))


def share_text(share: float, language: str) -> str:
    """Return a fraction as a percentage with two decimals (``98.77%`` or ``98,77 %``)."""
    return format_percent(share, 2, style=style_for(_language(language)))


def set_time_zone(zone: tzinfo | None) -> None:
    """Show times in ``zone``; ``None``, the default, is the computer's own (design note 22.13)."""
    _ZONE[0] = zone


def _moment(value: str) -> datetime | None:
    """Return a recorded ISO timestamp; ``None`` for other text or one without a zone."""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return None if moment.tzinfo is None else moment


def local_day(value: str) -> date | None:
    """Return the local day of a recorded ISO timestamp; ``None`` for text that is not one."""
    moment = _moment(value)
    return None if moment is None else moment.astimezone(_ZONE[0]).date()


def timestamp_text(value: str, language: str) -> str:
    """Return a recorded ISO timestamp as a date and ``HH:MM``, in local time.

    The files keep UTC, and :func:`utc_text` shows it in tooltips. Other text is unchanged.
    """
    moment = _moment(value)
    if moment is None:
        return value
    local = moment.astimezone(_ZONE[0])
    return f"{date_text(local.date(), language)} {local:%H:%M}"


def run_time_text(value: str, language: str) -> str:
    """Return when a run finished, to the second, in local time: two runs may share a minute.

    Other text is returned unchanged, as by :func:`timestamp_text`.
    """
    moment = _moment(value)
    if moment is None:
        return value
    local = moment.astimezone(_ZONE[0])
    return f"{date_text(local.date(), language)} {local:%H:%M:%S}"


def utc_text(value: str, language: str) -> str:
    """Return a recorded ISO timestamp as the files keep it: ``HH:MM:SS UTC``."""
    moment = _moment(value)
    if moment is None:
        return value
    utc = moment.astimezone(UTC)
    return f"{date_text(utc.date(), language)} {utc:%H:%M:%S} UTC"
