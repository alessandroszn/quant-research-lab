"""How far a lab project's projection can be trusted, in words (design note 22.14).

A fan chart looks equally sure whether its method is good or not. :func:`trust` says, next to it:

- how often the check's widest claim held: the share of outcomes inside the 90 % band, and on how
  many dates that do not overlap;
- whether the check judges the projection's own method, and how much history each learns from;
- how many separate dates the history allows at the projection's own horizon, which for twenty
  years on a twenty-year history is none.

:func:`starting_check` is the table a new check starts from: the projection's own method, and the
longest window that leaves :data:`MIN_DATES` separate one-year dates.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from qrlab.blocks import block
from qrlab.core.calendar import Frequency
from qrlab.experiments.answers import SentenceWriter
from qrlab.experiments.lab_projects import LAB_FOLDER, LabProject, lab_statuses
from qrlab.experiments.labels import Unit
from qrlab.lab import PERIODS_PER_YEAR, separate_dates
from qrlab.reporting.formatting import readable_name

__all__ = ["MIN_DATES", "starting_check", "trust", "with_estimation_error"]

MIN_DATES = 10
"""Separate one-year dates a new check's window leaves."""
_BAND = 90.0
_WINDOW = ("window_start", "window_end")
_SETTING = "estimation_uncertainty"
_DEFAULTS: Mapping[str, object] = {
    "horizons_years": [1], "origin_every": 1, "bands": [50, 80, 90], "paths": 1000,
}  # fmt: skip


def with_estimation_error(assumptions: Mapping[str, Any]) -> dict[str, Any]:
    """Return new assumptions with the estimate's error counted, where the method can.

    New projects start so, by the rule of design note 22.14: on the annual history of six
    countries the bands were better with it. A value already chosen is kept.
    """
    out = dict(assumptions)
    if out.get("method") in ("estimated", "bootstrap"):
        out.setdefault(_SETTING, True)
    return out


def starting_check(content: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the check a project's projection should start with, or ``None``.

    ``None`` without a projection, or when its history is too short for a check: a window of one
    year, the year ahead, and two separate dates.
    """
    future = content.get("analyses", {}).get("future", {})
    assumed = future.get("assumptions", {})
    if "method" not in assumed or any(key not in assumed for key in _WINDOW):
        return None
    yearly = _periods_per_year(content["portfolio"]["blocks"])
    periods = _periods(assumed, yearly)
    years = next(
        (n for dates in (MIN_DATES, 2) if (n := (periods - 1 - dates * yearly) // yearly) >= 1),
        None,
    )
    if years is None:
        return None
    return {
        "window_years": years,
        **copy.deepcopy(dict(_DEFAULTS)),
        "methods": {"projection": _method(assumed)},
    }


def trust(project: LabProject, workspace: Path, candidates: Sequence[str]) -> tuple[str, str]:
    """Return, in English and Italian, what the check says of the project's projection.

    Both are empty for a project without a projection. ``candidates`` are the portfolios shown.
    """
    if "future" not in project.analyses:
        return "", ""
    if "check" not in project.analyses:
        return (
            "Nothing checks this projection yet: add the analysis \N{LEFT DOUBLE QUOTATION MARK}"
            "Trust in the models\N{RIGHT DOUBLE QUOTATION MARK} in the Portfolio Lab.",
            "Nessuno ha ancora verificato questa previsione: aggiungi l'analisi "
            "\N{LEFT-POINTING DOUBLE ANGLE QUOTATION MARK}Affidabilità dei modelli"
            "\N{RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK} nel Portfolio Lab.",
        )
    analyses: Mapping[str, Any] = project.analyses
    check, future = analyses["check"], analyses["future"]
    assumed = future["assumptions"]
    own = _method(assumed)
    names = [str(k) for k, v in check["methods"].items() if _same(v, own)]
    method = names[0] if names else str(next(iter(check["methods"])))
    horizon = int(future["plan"]["horizon_years"])
    statuses = lab_statuses(project, workspace)
    found, old = {}, False
    for name in candidates:
        run = f"check-{name}"
        if statuses.get(run) not in ("current", "newer data", "stale"):
            continue
        folder = Path(workspace) / "results" / LAB_FOLDER / project.id / run
        row = _held(pd.read_csv(folder / "coverage.csv"), method, horizon)
        if row is not None:
            found[name] = row
            old = old or statuses[run] == "stale"
    if not found:
        return (
            "This projection has not been checked against the past yet: run the project's check.",
            "Questa previsione non è ancora stata verificata sul passato: esegui la verifica del "
            "progetto.",
        )
    en, it = _coverage_words(found)
    if old:
        en.append("The project changed after this check.")
        it.append("Il progetto è cambiato dopo questa verifica.")
    if not names:
        en.append("The check judges another method, not the projection's own.")
        it.append("La verifica giudica un altro metodo, non quello della previsione.")
    if all(key in assumed for key in _WINDOW):
        yearly = _periods_per_year(project.blocks)
        window = int(check["window_years"])
        periods = _periods(assumed, yearly)
        en.append(f"The check learned from {_years(window, 'en')} at a time, the projection from "
                  f"{_years(round(periods / yearly), 'en')}.")  # fmt: skip
        it.append(f"La verifica ha imparato da {_years(window, 'it')} alla volta, la previsione da "
                  f"{_years(round(periods / yearly), 'it')}.")  # fmt: skip
        if all(int(row["horizon_years"]) != horizon for row in found.values()):
            dates = separate_dates(periods, window=window * yearly, horizon=horizon * yearly)
            span_en, span_it = _years(horizon, "en"), _years(horizon, "it")
            en.append(f"At {span_en} ahead nothing was checked: this history holds "
                      f"{_dates(dates, 'en')}.")  # fmt: skip
            holds = "non contiene" if dates == 0 else "contiene"
            it.append(f"A {span_it} di distanza non è stato verificato nulla: questa storia "
                      f"{holds} {_dates(dates, 'it')}.")  # fmt: skip
    return " ".join(en), " ".join(it)


def _coverage_words(found: Mapping[str, pd.Series]) -> tuple[list[str], list[str]]:
    """Say how often the bands held, for one portfolio or for each."""
    en, it = SentenceWriter("en"), SentenceWriter("it")
    first = next(iter(found.values()))
    band, years = en(first["band"], Unit.COUNT), int(first["horizon_years"])
    if len(found) == 1:
        dates = int(first["independent_origins"])
        held_en = en(first["observed"], Unit.PERCENT)
        held_it = it.article("", first["observed"], Unit.PERCENT)
        return (
            [f"In the past the {band}% bands held {held_en} of the outcomes "
             f"{_years(years, 'en')} ahead ({_dates(dates, 'en')})."],
            [f"In passato le bande al {band} % hanno contenuto {held_it} dei risultati a "
             f"{_years(years, 'it')} ({_dates(dates, 'it')})."],
        )  # fmt: skip
    parts_en = [f"{readable_name(k)} {en(v['observed'], Unit.PERCENT)}" for k, v in found.items()]
    parts_it = [f"{readable_name(k)} {it(v['observed'], Unit.PERCENT)}" for k, v in found.items()]
    fewest = min(int(v["independent_origins"]) for v in found.values())
    return (
        [f"In the past the {band}% bands held this share of the outcomes {_years(years, 'en')} "
         f"ahead: {', '.join(parts_en)} (at least {_dates(fewest, 'en')})."],
        [f"In passato le bande al {band} % hanno contenuto questa quota dei risultati a "
         f"{_years(years, 'it')}: {', '.join(parts_it)} (almeno {_dates(fewest, 'it')})."],
    )  # fmt: skip


def _held(coverage: pd.DataFrame, method: str, horizon: int) -> pd.Series | None:
    """Return the coverage row to quote: the 90 % band, at the projection's horizon if checked."""
    own = coverage[(coverage["method"] == method) & coverage["observed"].notna()]
    own = own[own["band"] == (_BAND if (own["band"] == _BAND).any() else own["band"].max())]
    if own.empty:
        return None
    at = own[own["horizon_years"] == horizon]
    return (at if len(at) else own.sort_values("horizon_years")).iloc[-1]


def _method(assumptions: Mapping[str, Any]) -> dict[str, Any]:
    """Return assumptions as a method of the check: the same keys without the window's dates."""
    return {k: copy.deepcopy(v) for k, v in assumptions.items() if k not in _WINDOW}


def _same(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two methods are the same, a missing setting counting as off."""
    return {_SETTING: False, **one} == {_SETTING: False, **other}


def _periods_per_year(blocks: Sequence[str]) -> int:
    known = [block(b).frequency for b in blocks[:1]]
    return PERIODS_PER_YEAR[known[0] if known else Frequency.MONTHLY]


def _periods(assumptions: Mapping[str, Any], yearly: int) -> int:
    """Return the periods of the projection's window, first and last included."""
    first, last = (assumptions[key] for key in _WINDOW)
    assert isinstance(first, date)
    assert isinstance(last, date)
    months = 12 * (last.year - first.year) + last.month - first.month + 1
    return months if yearly == 12 else last.year - first.year + 1


def _years(n: int, language: str) -> str:
    if language == "it":
        return f"{n} ann{'o' if n == 1 else 'i'}"
    return f"{n} year{'' if n == 1 else 's'}"


def _dates(n: int, language: str) -> str:
    if language == "it":
        few = {0: "nessuna data separata", 1: "1 data separata"}
        return few.get(n, f"{n} date separate")
    return "no separate date" if n == 0 else f"{n} separate date{'' if n == 1 else 's'}"
