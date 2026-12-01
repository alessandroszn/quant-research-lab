"""HTML report of study 5 (what protection would have cost)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from qrlab.reporting.formatting import Language, format_number, format_percent, style_for
from qrlab.reporting.html import Report, Section
from qrlab.reporting.tables import Table

__all__ = ["build_protection_report"]

_STYLE = style_for(Language.EN)
_REFERENCES = (
    "Kenneth R. French Data Library (Europe market factors). European Central Bank: euro "
    "reference exchange rates, EONIA, euro short-term rate and euro-area HICP.",
    "Carr, P. and Wu, L. (2009), Variance risk premiums, Review of Financial Studies 22(3).",
    "Israelov, R. (2019), Pathetic protection: the elusive benefits of protective puts, Journal "
    "of Alternative Investments 21(3).",
    "Israelov, R. and Klein, M. (2016), Risk and return of equity index collar strategies, "
    "Journal of Alternative Investments 19(1).",
    "Politis, D. N. and Romano, J. P. (1994), The stationary bootstrap, Journal of the "
    "American Statistical Association 89(428).",
)
_PERCENT = {"H1", "H4", "H5"}  # estimates in return units; H2 is a ratio, H3 a Sharpe


def build_protection_report(
    *,
    title: str,
    hypothesis: str,
    facts: Sequence[tuple[str, str]],
    tests: pd.DataFrame,
    measures: pd.DataFrame,
    sensitivity: pd.DataFrame,
    break_even: pd.DataFrame,
) -> Report:
    """Assemble the report from the kind's tables; it formats, and computes nothing."""
    return Report(
        title=title,
        language=Language.EN,
        facts=(("Hypotheses", hypothesis), *facts),
        warnings=(
            "Hypothetical options: there are no quotes. The premiums come from a stated rule "
            "(a ratio times realised volatility, a skew and a spread), and the answer moves with "
            "it; the sensitivity and the break-even ratio show how far.",
            "One history and a proxy index (Ken French Europe in euros, total return); listed "
            "index options are on price indices. Monthly marks only. No taxes.",
        ),
        sections=(
            _tests_section(tests),
            _measures_section(measures),
            _break_even_section(break_even),
            _sensitivity_section(sensitivity),
        ),
        footer=("Research analytics, not investment advice.", *_REFERENCES),
    )


def _tests_section(frame: pd.DataFrame) -> Section:
    rows = []
    for key, row in frame.iterrows():
        fmt = _pct if key in _PERCENT else _num
        rows.append(
            (
                str(key),
                str(row["statement"]),
                fmt(row["estimate"]),
                f"[{fmt(row['low'])}, {fmt(row['high'])}]",
                _num(row["p_value"], 4),
                _num(row["adjusted"], 4),
                "yes" if bool(row["supported"]) else "no",
            )
        )
    table = Table(
        title="Pre-registered hypotheses",
        columns=("", "Hypothesis", "Estimate", "90 % interval", "p-value", "Holm", "Supported"),
        rows=tuple(rows),
        align=("left", "left", *("right",) * 4, "left"),
        notes=(
            "One-sided bootstrap p-values (whole roll periods resampled), Holm-adjusted over the "
            "five. H1 and H5: mean return difference per roll period; H2: ratio of monthly "
            "volatilities; H3: Sharpe ratio difference; H4: maximum drawdown difference.",
        ),
    )
    return Section(title="Hypotheses", paragraphs=(), tables=(table,), figures=())


def _measures_section(frame: pd.DataFrame) -> Section:
    rows = tuple(
        (
            str(name),
            _pct(row["annualised_return"]),
            _pct(row["annualised_volatility"]),
            _num(row["sharpe"]),
            _pct(row["max_drawdown"]),
            _pct(row["real_annualised_return"]),
            _pct(row["real_max_drawdown"]),
        )
        for name, row in frame.iterrows()
    )
    table = Table(
        title="The three series over the tests' months",
        columns=(
            "Series",
            "Return p.a.",
            "Volatility p.a.",
            "Sharpe",
            "Max drawdown",
            "Real return p.a.",
            "Real max drawdown",
        ),
        rows=rows,
        align=("left", *("right",) * 6),
        notes=("Nominal euros unless marked real (HICP). Sharpe over euro cash.",),
    )
    return Section(title="Measures", paragraphs=(), tables=(table,), figures=())


def _break_even_section(frame: pd.DataFrame) -> Section:
    rows = tuple(
        (str(name), _num(row["low"]), _num(row["high"]), _num(row["ratio"], 4), str(row["note"]))
        for name, row in frame.iterrows()
    )
    table = Table(
        title="Break-even volatility ratio",
        columns=("Strategy", "Searched from", "to", "Ratio", "Note"),
        rows=rows,
        align=("left", "right", "right", "right", "left"),
        notes=("Descriptive: no test.",),
    )
    return Section(title="Break-even", paragraphs=(), tables=(table,), figures=())


def _sensitivity_section(frame: pd.DataFrame) -> Section:
    rows = tuple(
        (
            str(row["change"]),
            _num(row["value"]),
            str(row["strategy"]),
            _pct(row["return_difference"]),
            _num(row["volatility_ratio"]),
            _num(row["sharpe_difference"]),
            _pct(row["drawdown_difference"]),
        )
        for _, row in frame.iterrows()
    )
    table = Table(
        title="One choice changed at a time",
        columns=(
            "Change",
            "Value",
            "Strategy",
            "Return difference p.a.",
            "Volatility ratio",
            "Sharpe difference",
            "Drawdown difference",
        ),
        rows=rows,
        align=("left", "right", "left", *("right",) * 4),
        notes=("Descriptive: no test. Against the unprotected equities over the same months.",),
    )
    return Section(title="Sensitivity", paragraphs=(), tables=(table,), figures=())


def _pct(value: object) -> str:
    number = float(value)  # type: ignore[arg-type]
    return format_percent(number, 2, style=_STYLE) if math.isfinite(number) else "n/a"


def _num(value: object, decimals: int = 2) -> str:
    number = float(value)  # type: ignore[arg-type]
    return format_number(number, decimals, style=_STYLE) if math.isfinite(number) else "n/a"
