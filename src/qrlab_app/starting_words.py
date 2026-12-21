"""The starting values of new analyses, in words (design note 22.10d).

They are the library's (:mod:`qrlab.experiments.starting_values`): :func:`starting_line` says which
ones a new analysis took, so they are never applied in silence.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from qrlab.experiments.starting_values import Change, starting_name
from qrlab_app.display import cell_text, date_text
from qrlab_app.strings import tr

__all__ = ["starting_line", "value_text"]


def value_text(name: str, value: object, language: str) -> str:
    """Return a starting value as the settings page and the new analysis's line show it."""
    if isinstance(value, date):
        return date_text(value, language)
    if name in ("capital_gains_tax", "proportional_cost") and isinstance(value, int | float):
        return f"{cell_text(float(value) * 100.0, language)} %"
    if isinstance(value, int | float):
        return cell_text(float(value), language)
    return str(value)


def starting_line(changes: Sequence[Change], language: str) -> str:
    """Return the line a new analysis shows for the starting values it took, or ``""``."""
    if not changes:
        return ""
    seen: dict[str, object] = {}
    for change in changes:
        seen.setdefault(change.value, change.new)
    items = " · ".join(
        f"{starting_name(name, language)} {value_text(name, value, language)}"
        for name, value in seen.items()
    )
    return tr("start.line", language, items=items)
