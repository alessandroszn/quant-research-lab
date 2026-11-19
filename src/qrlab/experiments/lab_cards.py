"""The Portfolio Lab's comparison as cards, one group per question (design note 14.6b, R7).

The comparison table (:func:`qrlab.experiments.lab_projects.lab_comparison`) holds every number
the analyses wrote for each candidate, with its tag and status. The Lab screen shows a few of
them first, as cards grouped by the question they answer, and the full table under *Details*.
This module says which rows: it picks and copies, and computes nothing.

- **The past** (history): the net annualised return and the deepest fall, after inflation for
  a real project, in nominal terms otherwise.
- **The future** (future): the chance of the goal and the median final wealth in today's money.
- **Trust in the models** (check): the share of outcomes the 90 % band held, per method and
  horizon.
- **What if** (shocks): each candidate's worst shock, the row with the lowest nominal return;
  its value is that row's own cell.
- **Construction** (construction): the annual volatility and the effective number of bets.

A run that did not finish, or whose project changed since, keeps its status on its card.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.experiments.labels import Unit

__all__ = ["CardValue", "LabCard", "LabQuestion", "lab_questions"]


@dataclass(frozen=True)
class CardValue:
    """One number on a card: its words, its value as the analysis wrote it, unit and tag."""

    en: str
    it: str
    value: float
    unit: Unit
    tag: str

    def text(self, language: str) -> str:
        """Return the words in ``language``."""
        return self.it if language == "it" else self.en


@dataclass(frozen=True)
class LabCard:
    """One candidate's card for one question; ``status`` is the run's (``current``, ...)."""

    candidate: str
    status: str
    numbers: tuple[CardValue, ...]


@dataclass(frozen=True)
class LabQuestion:
    """The cards of one analysis, under the question it answers."""

    analysis: str
    en: str
    it: str
    cards: tuple[LabCard, ...]

    def text(self, language: str) -> str:
        """Return the question in ``language``."""
        return self.it if language == "it" else self.en


_Rows = pd.DataFrame
_Picker = Callable[[_Rows, bool], list[CardValue]]


def _row_parts(row: str) -> dict[str, str]:
    """Read a comparison row's keys (``method=estimated, band=90``) as a mapping."""
    pairs = (part.partition("=") for part in row.split(", "))
    return {key: value for key, mark, value in pairs if mark}


def _value(rows: _Rows, measure: str, en: str, it: str, unit: Unit) -> list[CardValue]:
    found = rows[rows["measure"] == measure]
    if found.empty:
        return []
    line = found.iloc[0]
    return [CardValue(en, it, float(line["value"]), unit, str(line["tag"]))]


def _history(rows: _Rows, real: bool) -> list[CardValue]:
    ledger = rows[rows["row"] == f"ledger={'net_real' if real else 'net_nominal'}"]
    terms = (", after inflation", ", al netto dell'inflazione") if real else ("", "")
    return [
        *_value(ledger, "annualised_return", f"Net annualised return{terms[0]}",
                f"Rendimento annualizzato netto{terms[1]}", Unit.PERCENT),
        *_value(ledger, "max_drawdown", "Deepest fall", "Caduta massima", Unit.PERCENT),
    ]  # fmt: skip


def _future(rows: _Rows, real: bool) -> list[CardValue]:
    return [
        *_value(rows, "p_goal", "Chance of the goal", "Probabilità dell'obiettivo", Unit.PERCENT),
        *_value(rows, "real_p50", "Median final wealth, in today's money",
                "Patrimonio finale mediano, a prezzi di oggi", Unit.MONEY),
    ]  # fmt: skip


def _check(rows: _Rows, real: bool) -> list[CardValue]:
    out = []
    for _, line in rows[rows["measure"] == "observed"].iterrows():
        keys = _row_parts(str(line["row"]))
        try:
            band = float(keys.get("band", "nan"))
        except ValueError:
            continue
        if band != 90:
            continue
        method, years = keys.get("method", ""), keys.get("horizon_years", "")
        out.append(
            CardValue(
                f"90% band held, {method}, {years}-year horizon",
                f"Banda del 90 % rispettata, {method}, orizzonte {years} a.",
                float(line["value"]),
                Unit.PERCENT,
                str(line["tag"]),
            )
        )
    return out


def _shocks(rows: _Rows, real: bool) -> list[CardValue]:
    nominal = rows[(rows["measure"] == "nominal_return") & rows["value"].notna()]
    if nominal.empty:
        return []
    worst = nominal.iloc[int(np.argmin(nominal["value"].to_numpy(dtype=float)))]  # its cell
    shock = _row_parts(str(worst["row"])).get("shock", "")
    return [
        CardValue(f"Worst shock: {shock}", f"Shock peggiore: {shock}", float(worst["value"]),
                  Unit.PERCENT, str(worst["tag"]))
    ]  # fmt: skip


def _construction(rows: _Rows, real: bool) -> list[CardValue]:
    return [
        *_value(rows, "annual_volatility", "Volatility, a year", "Volatilità annua", Unit.PERCENT),
        *_value(rows, "effective_bets", "Effective bets", "Scommesse effettive", Unit.RATIO),
    ]


_QUESTIONS: tuple[tuple[str, str, str, _Picker], ...] = (
    ("history", "How would they have done in the past?", "Come sarebbero andati nel passato?",
     _history),
    ("future", "Do they reach the goal?", "Raggiungono l'obiettivo?", _future),
    ("check", "How far can the models be trusted?", "Quanto ci si può fidare dei modelli?",
     _check),
    ("shocks", "What would a crisis do to them?", "Cosa farebbe loro una crisi?", _shocks),
    ("construction", "How do they spread their risk?", "Come distribuiscono il rischio?",
     _construction),
)  # fmt: skip
"""Analysis -> its question (English, Italian) and the rows its cards show."""

_STATUS_ORDER: Mapping[str, int] = {"failed": 0, "not run": 1, "stale": 2, "current": 3}


def lab_questions(comparison: pd.DataFrame, *, real: bool) -> list[LabQuestion]:
    """Return the cards of every analysis in ``comparison``, in the order of the questions.

    A candidate's card carries the least favourable status of its rows (a failed or stale run
    is never hidden behind a current one) and the values above, copied with their tags.
    """
    out = []
    for analysis, en, it, picker in _QUESTIONS:
        rows = comparison[comparison["analysis"] == analysis]
        if rows.empty:
            continue
        cards = []
        for candidate in dict.fromkeys(rows["candidate"]):
            own = rows[rows["candidate"] == candidate]
            status = min(own["status"], key=lambda s: _STATUS_ORDER.get(str(s), -1))
            picked = picker(own[own["measure"] != ""], real)
            shown = tuple(v for v in picked if not math.isnan(v.value))
            cards.append(LabCard(str(candidate), str(status), shown))
        out.append(LabQuestion(analysis, en, it, tuple(cards)))
    return out
