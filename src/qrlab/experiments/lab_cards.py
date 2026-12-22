"""The Portfolio Lab's comparison as cards, one group per question (design note 14.6b, R7).

The comparison table (:func:`qrlab.experiments.lab_projects.lab_comparison`) holds every number
the analyses wrote for each candidate, with its tag and status. The Lab screen shows a few of
them first, as cards grouped by the question they answer, and the full table under *Details*.
This module says which rows: it picks and copies, and computes nothing.

- **The past** (history): the net annualised return and the deepest fall, after inflation for
  a real project, in nominal terms otherwise; for a candidate holding a protected sleeve, the
  same two without the protection (17.7d).
- **The future** (future): the chance of the goal, the median final wealth in today's money,
  the median deepest fall after inflation and the chance of a fall beyond 30 %.
- **Trust in the models** (check): the share of outcomes the 90 % band held, per method and
  horizon.
- **What if** (shocks): each candidate's worst shock, the row with the lowest nominal return;
  its value is that row's own cell.
- **Construction** (construction): the annual volatility and the effective number of bets.

A run that did not finish, or whose project changed since, keeps its status on its card. A
candidate an analysis leaves out (it holds a protected sleeve the analysis does not model) has
a card with the status *not applicable* and the reason instead of numbers. When the history
runs cover different periods (``periods.csv``), the past's question carries a notice naming
them (design note 17.7c).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.experiments.labels import Unit
from qrlab.reporting.formatting import readable_name

__all__ = ["NOT_APPLICABLE", "CardValue", "LabCard", "LabQuestion", "lab_questions"]

NOT_APPLICABLE = (
    "holds a protected sleeve, which this analysis does not model",
    "detiene una sleeve protetta, che questa analisi non modella",
)
"""The reason on a *not applicable* card, in English and Italian."""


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
    reason_en: str = ""  # why there are no numbers (a candidate the analysis leaves out)
    reason_it: str = ""

    def reason(self, language: str) -> str:
        """Return the reason in ``language`` (empty when the card has numbers to show)."""
        return self.reason_it if language == "it" else self.reason_en


@dataclass(frozen=True)
class LabQuestion:
    """The cards of one analysis, under the question it answers."""

    analysis: str
    en: str
    it: str
    cards: tuple[LabCard, ...]
    notice_en: str = ""  # e.g. the candidates' histories cover different periods
    notice_it: str = ""

    def text(self, language: str) -> str:
        """Return the question in ``language``."""
        return self.it if language == "it" else self.en

    def notice(self, language: str) -> str:
        """Return the question's notice in ``language`` (empty when there is none)."""
        return self.notice_it if language == "it" else self.notice_en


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
        *_value(rows[rows["row"] == "measure=annualised_return"], "without",
                f"Without protection: net annualised return{terms[0]}",
                f"Senza protezione: rendimento annualizzato netto{terms[1]}", Unit.PERCENT),
        *_value(rows[rows["row"] == "measure=max_drawdown"], "without",
                "Without protection: deepest fall", "Senza protezione: caduta massima",
                Unit.PERCENT),
    ]  # fmt: skip


def _future(rows: _Rows, real: bool) -> list[CardValue]:
    return [
        *_value(rows, "p_goal", "Chance of the goal", "Probabilità dell'obiettivo", Unit.PERCENT),
        *_value(rows, "real_p50", "Median final wealth, in today's money",
                "Patrimonio finale mediano, a prezzi di oggi", Unit.MONEY),
        *_value(rows, "max_drawdown_p50", "Median deepest fall, after inflation",
                "Caduta massima mediana, al netto dell'inflazione", Unit.PERCENT),
        *_value(rows, "p_deeper_30", "Chance of a fall beyond 30%",
                "Probabilità di una caduta oltre il 30 %", Unit.PERCENT),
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
    shock = readable_name(_row_parts(str(worst["row"])).get("shock", ""))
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

_STATUS_ORDER: Mapping[str, int] = {
    "failed": 0, "not run": 1, "stale": 2, "newer data": 3, "current": 4, "not applicable": 5,
}  # fmt: skip
_LEFT_OUT = "not applicable"


def lab_questions(
    comparison: pd.DataFrame,
    *,
    real: bool,
    periods: pd.DataFrame | None = None,
    trust: tuple[str, str] = ("", ""),
) -> list[LabQuestion]:
    """Return the cards of every analysis in ``comparison``, in the order of the questions.

    A candidate's card carries the least favourable status of its rows (a failed, stale or
    newer-data run is never hidden behind a current one) and the values above, copied with
    their tags; a *not applicable* card carries its reason. ``periods`` (``periods.csv``) adds
    the notice to the past's question when the history runs' first or last dates differ;
    ``trust`` (:func:`qrlab.experiments.trust.trust`) is the future's notice.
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
            reason = NOT_APPLICABLE if status == _LEFT_OUT else ("", "")
            cards.append(LabCard(str(candidate), str(status), shown, *reason))
        notice = {"history": _periods_notice(periods), "future": trust}.get(analysis, ("", ""))
        out.append(LabQuestion(analysis, en, it, tuple(cards), *notice))
    return out


def _periods_notice(periods: pd.DataFrame | None) -> tuple[str, str]:
    """Name the history runs' periods when they differ; the dates are copied as written."""
    if periods is None or len(periods) < 2:
        return "", ""
    firsts, lasts = periods["first"].astype(str), periods["last"].astype(str)
    if _same(firsts) and _same(lasts):
        return "", ""
    names = [readable_name(name) for name in periods["candidate"].astype(str)]
    if _same(lasts):
        en = ", ".join(f"{n} from {f}" for n, f in zip(names, firsts, strict=True))
        it = ", ".join(f"{n} dal {f}" for n, f in zip(names, firsts, strict=True))
        keys = ("start", "start")
    else:
        triples = list(zip(names, firsts, lasts, strict=True))
        en = ", ".join(f"{n} from {f} to {la}" for n, f, la in triples)
        it = ", ".join(f"{n} dal {f} al {la}" for n, f, la in triples)
        keys = ("start and end", "start e end")
    return (
        f"The candidates' histories cover different periods ({en}): set {keys[0]} in the "
        "history analysis to compare them over the same months.",
        f"Le storie dei candidati coprono periodi diversi ({it}): imposta {keys[1]} "
        "nell'analisi storica per confrontarli sugli stessi mesi.",
    )


def _same(values: pd.Series) -> bool:
    """Whether every value is the first one."""
    return bool((values == values.iloc[0]).all())
