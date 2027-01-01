"""Labels and units of every output, in Italian and English (design note 14.6b, step R2).

Each analysis writes tables and scalars whose columns are named for code (``p_goal``,
``annual_volatility``). This module says what each one is, in words a person uses, and in
which unit it is written, so that the app, the command line and the reports show the same
thing:

- **per table:** a title, and a label and unit for each column. A column name can mean
  different things in different tables (``developed_equity`` is a growth index in one, a
  weight in another, a correlation in a third), so tables override the common glossary;
- **dynamic columns:** columns named after blocks, candidates or bands follow a rule
  (``balanced_p50`` is *balanced, 50th percentile*);
- **scalars:** the same, per kind.

Nothing here computes a number: :func:`format_value` only writes one in a unit and a
language. A fraction in ``percent`` is shown times 100 (``0.0287`` is ``2,9 %``).
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping

from qrlab.blocks import CATALOGUE
from qrlab.experiments.labels import (
    _account,
    _derivatives,
    _economy,
    _explain,
    _lab,
    _portfolio,
    _research,
    _risk,
)
from qrlab.experiments.labels._cells import cell_words, is_known_cell, italian_date
from qrlab.experiments.labels._notes import ADVICE_NOTE, KIND_NOTES, Note
from qrlab.experiments.labels._scalars import SCALARS
from qrlab.experiments.labels._words import (
    _VARIED,
    _WORDS,
    COMMON,
    B,
    K,
    Label,
    M,
    N,
    P,
    R,
    TableLabels,
    Unit,
    _l,
)
from qrlab.reporting.formatting import (
    Language,
    format_number,
    format_percent,
    format_significant,
    readable_name,
    style_for,
)

__all__ = [
    "ADVICE_NOTE",
    "COMMON",
    "KIND_NOTES",
    "SCALARS",
    "TABLES",
    "Label",
    "Note",
    "TableLabels",
    "Unit",
    "cell_words",
    "column_label",
    "format_value",
    "is_known_cell",
    "italian_date",
    "kind_notes",
    "scalar_label",
    "shown_value",
    "table_title",
]


TABLES: Mapping[tuple[str, str], TableLabels] = {
    **_research.TABLES,
    **_lab.TABLES,
    **_derivatives.TABLES,
    **_risk.TABLES,
    **_portfolio.TABLES,
    **_account.TABLES,
    **_explain.TABLES,
    **_economy.TABLES,
    ("study_protection", "rolls"): _lab.TABLES[("history_lab", "rolls")],
}
"""(kind, table) -> its title and the columns that differ from :data:`COMMON`."""


def _block_name(block_id: str, language: str) -> str | None:
    item = CATALOGUE.get(block_id)
    if item is None:
        return None
    return item.name_it if language == "it" else item.name_en


_PERCENTILE = re.compile(r"^(?P<name>.+)_p(?P<q>5|25|50|75|95)$")
_UPPER = re.compile(r"^P(?P<q>5|25|50|75|95)$")
_EDGE = re.compile(r"^(?P<name>.+)_(?P<edge>lower|upper)$")  # 22.19: a block's interval
_INSIDE = re.compile(r"^inside_(?P<band>\d+)$")
_INTERVAL = re.compile(r"^(?P<mean>mean_)?interval_score_(?P<band>\d+)$")  # 22.14
_BIN = re.compile(r"^bin_(?P<bin>\d+)$")
_WEIGHT = re.compile(r"^weight_(?P<block>.+)$")
_VALUE = re.compile(r"^value_(?P<ccy>[A-Z]{3})$")
_AFTER = re.compile(r"^after_(?P<days>\d+)_days$")  # 22.10c: the what-if tables
_REGIME = re.compile(r"^(?P<what>filtered|smoothed) regime (?P<n>\d+)$")  # 22.17
_POINTS = re.compile(r"^volatility_(?P<way>plus|minus)_(?P<points>[\d.]+)$")
_SERIES = {
    "real": ("real", "reale", M), "nominal": ("nominal", "nominale", M),
    "after_tax": ("after taxes", "dopo le tasse", M), "difference": ("difference", "differenza", M),
}  # fmt: skip


def _rule(column: str) -> Label | None:
    """Return the label of a column named by a rule (percentiles, bands, bins, weights)."""
    if match := _UPPER.match(column):
        q = match["q"]
        return _l(f"{q}th percentile", f"{q}° percentile", M)
    if (match := _EDGE.match(column)) and match["name"] in CATALOGUE:
        item = CATALOGUE[match["name"]]
        low = match["edge"] == "lower"
        return _l(f"{item.name_en}, interval {'from' if low else 'to'}",
                  f"{item.name_it}, intervallo {'da' if low else 'a'}", R)  # fmt: skip
    if match := _PERCENTILE.match(column):
        name, q = match["name"], match["q"]
        shown = readable_name(name)
        en, it, unit = _SERIES.get(name, (shown, shown, M))
        return _l(f"{en}, {q}th percentile", f"{it}, {q}° percentile", unit)
    if match := _INSIDE.match(column):
        b = match["band"]
        return _l(f"Inside the {b}% band", f"Dentro la banda del {b} %", B)
    if match := _INTERVAL.match(column):
        b = match["band"]
        if match["mean"]:
            return _l(f"Mean score of the {b}% band", f"Punteggio medio della banda del {b} %", N)
        return _l(f"Score of the {b}% band", f"Punteggio della banda del {b} %", N)
    if match := _BIN.match(column):
        n = match["bin"]
        return _l(f"Tenth {n}", f"Decimo {n}", K)
    if match := _WEIGHT.match(column):
        block = match["block"]
        en = _block_name(block, "en") or block
        it = _block_name(block, "it") or block
        return _l(f"Weight: {en}", f"Peso: {it}", P)
    if match := _AFTER.match(column):
        days = int(match["days"])
        if days == 0:
            return _l("Today", "Oggi", M)
        return _l(f"After {days} day{'' if days == 1 else 's'}",
                  f"Dopo {days} giorn{'o' if days == 1 else 'i'}", M)  # fmt: skip
    if column == "volatility_unchanged":
        return _l("Volatility as it is", "Volatilità com'è", M)
    if match := _POINTS.match(column):
        sign = "+" if match["way"] == "plus" else "\N{MINUS SIGN}"
        points = match["points"]
        return _l(f"Volatility {sign}{points} points",
                  f"Volatilità {sign}{points.replace('.', ',')} punti", M)  # fmt: skip
    if match := _VALUE.match(column):
        return _l(f"Value ({match['ccy']})", f"Valore ({match['ccy']})", M)
    return None


def column_label(kind: str, table: str, column: str) -> Label | None:
    """Return the label of a column of a kind's table, or ``None`` if it is not declared."""
    spec = TABLES.get((kind, table))
    if spec is not None and column in spec.columns:
        return spec.columns[column]
    if spec is not None and spec.named and spec.others is not None:
        return _l(column, column, spec.others)
    if column in COMMON and not (spec is not None and spec.others is not None
                                 and column in CATALOGUE):  # fmt: skip
        return COMMON[column]
    if (rule := _rule(column)) is not None:
        return rule
    if spec is not None and spec.others is not None and (match := _REGIME.match(column)):
        n = match["n"]
        if match["what"] == "smoothed":
            return _l(
                f"Regime {n}, with all the data", f"Regime {n}, con tutti i dati", spec.others
            )
        return _l(f"Regime {n}, with the data to that day",
                  f"Regime {n}, con i dati fino a quel giorno", spec.others)  # fmt: skip
    if spec is not None and spec.others is not None:
        # A name in lower case is a config's; one in capitals (Mkt-RF) is the source's own.
        shown = readable_name(column) if column == column.lower() else column
        en = _block_name(column, "en") or shown
        it = _block_name(column, "it") or shown
        return _l(en, it, spec.others)
    return None


def table_title(kind: str, table: str, language: str) -> str | None:
    """Return a table's title in ``language``, or ``None`` if it is not declared."""
    spec = TABLES.get((kind, table))
    if spec is None:
        return None
    return spec.it if language == "it" else spec.en


_CANDIDATE_SCALAR = re.compile(r"^(?P<name>.+)_(?P<what>p_goal|p_depleted|reverse_distance)$")
_HYPOTHESIS_SCALAR = re.compile(r"^(?P<h>H\d+)_(?P<scenario>[a-z]+)_supported$")


def scalar_label(name: str) -> Label | None:
    """Return the label of a scalar, or ``None`` if it is not declared."""
    if name in SCALARS:
        return SCALARS[name]
    if match := _HYPOTHESIS_SCALAR.match(name):
        h, scenario = match["h"], match["scenario"]
        return _l(f"{h} supported ({scenario})", f"{h} confermata ({scenario})", B)
    if match := _CANDIDATE_SCALAR.match(name):
        base, shown = COMMON[match["what"]], readable_name(match["name"])
        return _l(f"{shown}: {base.en.lower()}", f"{shown}: {base.it.lower()}", base.unit)
    return None


_DECIMALS = {Unit.PERCENT: 1, Unit.INDEX: 3, Unit.RATIO: 2, Unit.CORRELATION: 2}
_MONEY_CENTS_BELOW = 1000.0  # small amounts (a trade's cost) keep their cents


def format_value(value: object, unit: Unit, language: str) -> str:
    """Write a value in its unit and language; text and missing values as they are."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):  # an empty cell, of text or of numbers
        return "—"
    lang = Language.IT if language == "it" else Language.EN
    style = style_for(lang)
    if unit is Unit.BOOL or isinstance(value, bool) or type(value).__name__ == "bool_":
        yes = str(value).strip().lower() in ("true", "1")
        if str(value).strip().lower() not in ("true", "false", "1", "0"):
            return str(value)
        return ("Sì" if yes else "No") if lang is Language.IT else ("Yes" if yes else "No")
    if unit is Unit.BLOCK:
        return _block_name(str(value), language) or str(value)
    if unit is Unit.NAME and isinstance(value, str):
        return readable_name(value)
    if unit is Unit.SETTING:
        setting = _VARIED.get(str(value)) or _WORDS.get(str(value))
        return str(value) if setting is None else setting.it if language == "it" else setting.en
    if unit in (Unit.TEXT, Unit.NAME) and isinstance(value, float) and value.is_integer():
        return str(int(value))  # a year written as 1995.0
    if unit in (Unit.TEXT, Unit.NAME) or not isinstance(value, numbers.Real):
        return str(value)
    number = float(value)
    if math.isinf(number):
        return "∞" if number > 0 else "-∞"
    if unit is Unit.PERCENT:
        return format_percent(number, _DECIMALS[unit], style=style)
    if unit is Unit.MONEY:
        cents = 2 if abs(number) < _MONEY_CENTS_BELOW else 0
        return format_number(number, cents, style=style)
    if unit in _DECIMALS:
        return format_number(number, _DECIMALS[unit], style=style)
    if unit in (Unit.COUNT, Unit.YEARS, Unit.PERIODS) and number.is_integer():
        return format_number(number, 0, style=style)
    if unit is Unit.PVALUE:
        return format_number(number, 3, style=style)
    return format_significant(number, 4, style=style)


_NOT_BLOCKS = frozenset({"inflation", "(unmapped)"})  # an own series keeps its key as it is


def shown_value(
    kind: str, table: str, column: str, value: object, unit: Unit, language: str
) -> str:
    """Write a value of a run for a reader: a recorded text in words, a number in its unit.

    Parameters
    ----------
    kind, table, column
        Where the value was written; a scalar has the table ``"scalars"`` (:func:`cell_words`).
    value
        The value as recorded.
    unit
        The unit of its column's or scalar's label.
    language
        ``"it"`` or ``"en"``.

    Returns
    -------
    str
        The text to show. A recorded text without words of its own is shown as
        :func:`format_value` writes it.
    """
    if (
        isinstance(value, str)
        and unit in (Unit.TEXT, Unit.NAME)
        and is_known_cell(kind, table, column, value)
    ):
        return cell_words(kind, table, column, value, language)
    shown = format_value(value, unit, language)
    if (unit is Unit.SETTING and shown == value) or (unit is Unit.BLOCK and shown in _NOT_BLOCKS):
        # Not a setting's choice but a leg's name; the library's own rows among the blocks.
        return cell_words(kind, table, column, shown, language)
    return shown


def kind_notes(kind: str, language: str) -> tuple[str, ...]:
    """Return a kind's notice as short points in ``language``, the not-advice line last.

    A kind without declared points gets the not-advice line alone.
    """
    notes = (*KIND_NOTES.get(kind, ()), ADVICE_NOTE)
    return tuple(n.it if language == "it" else n.en for n in notes)
