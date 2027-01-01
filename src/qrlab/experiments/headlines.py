"""The answer first: each kind's headline numbers and main chart (design note 14.6b, step R3).

A finished run's results page opens with a few headline numbers and one chart, before the
full tables. This module says, per kind, which numbers and which chart, chosen from what the
run already wrote:

- **headlines** are copies of scalars or of table cells, with their label, unit and tag.
  Where a rule picks a row (the worst shock of each candidate, the worst scenario), the
  number shown is that row's own cell, not a new number;
- **the main chart** is one of the run's dated tables and the columns to draw.

Nothing is computed, so the full tables always show the same numbers.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qrlab.experiments.labels import (
    Label,
    Unit,
    column_label,
    scalar_label,
    shown_value,
)

__all__ = [
    "BAR_CHARTS",
    "DATED_LONG_CHARTS",
    "LOG_AXES",
    "LONG_CHARTS",
    "MAIN_CHARTS",
    "MAX_HEADLINES",
    "WIDE_CHARTS",
    "Band",
    "BarChart",
    "BarPlan",
    "ChartPlan",
    "Headline",
    "MainChart",
    "Reference",
    "bar_plan",
    "chart_plan",
    "headlines",
    "main_chart",
]

MAX_HEADLINES = 6
"""At most this many headline numbers (one per candidate, at most six candidates)."""


@dataclass(frozen=True)
class Headline:
    """One headline number: its words in both languages, the value as recorded, its unit."""

    en: str
    it: str
    value: object
    unit: Unit
    tag: str

    def text(self, language: str) -> str:
        """Return the words in ``language``."""
        return self.it if language == "it" else self.en


@dataclass(frozen=True)
class Band:
    """A band around a line: the columns of its lower and upper edge.

    ``{name}`` stands for the line's name, the ``name`` group of the chart's column pattern
    (``{name}_p5`` and ``{name}_p95`` around ``balanced_p50``).
    """

    lower: str
    upper: str


@dataclass(frozen=True)
class Reference:
    """A reference line, with its value taken from the run.

    ``source`` is ``"parameter"`` (a dotted path in the config's ``[parameters]``) or
    ``"scalar"``. ``axis`` is ``"y"`` for a level (the goal) or ``"x"`` for a date or a year
    (the year the money ran out).
    """

    source: str
    key: str
    axis: str
    en: str
    it: str

    def text(self, language: str) -> str:
        """Return the label in ``language``."""
        return self.it if language == "it" else self.en


@dataclass(frozen=True)
class MainChart:
    """The table a kind's results page charts first, and how (design 14.6b, R3 and R8).

    ``columns`` is a regular expression matched against the column names: the lines. Each line
    may have ``bands`` around it, the run may give ``references``, the rows where a boolean
    column ``markers`` is true are marked on the first line, and the columns in ``flip`` are
    drawn with their sign changed (a VaR, written as a positive loss, drawn as the return it is
    a threshold for). Nothing else is done to the numbers.
    """

    table: str
    columns: str
    bands: tuple[Band, ...] = ()
    references: tuple[Reference, ...] = ()
    markers: str | None = None
    flip: tuple[str, ...] = ()
    by: str | None = None  # a long table's grouping column: one line per group (17.1c)
    or_table: str = ""  # the table to draw when a run does not write ``table`` (22.22)

    def table_of(self, tables: Collection[str]) -> str | None:
        """Return the table to draw among those a run wrote, or ``None``."""
        return next((t for t in (self.table, self.or_table) if t in tables), None)


_FAN = (Band("{name}_p25", "{name}_p75"), Band("{name}_p5", "{name}_p95"))
_GOAL = Reference("parameter", "goal_real", "y", "Goal, in today's money",
                  "Obiettivo, a prezzi di oggi")  # fmt: skip

LONG_CHARTS: Mapping[tuple[str, str], tuple[str, tuple[str, ...]]] = {
    ("option_pricing", "profiles"): (
        "contract",
        ("value", "payoff_at_expiry", "delta", "gamma", "vega"),
    ),
    ("option_pricing", "convergence"): ("contract", ("value", "reference", "lower", "upper")),
    ("option_pricing", "exercise_boundary"): ("contract", ("critical_spot",)),
    ("option_pricing", "smile"): (
        "expiry",
        ("implied_volatility", "without_jumps"),
    ),  # Heston (17.6c, 21.3)
    ("option_pricing", "step_bias"): ("series", ("value", "reference")),
    ("vol_surface", "surface"): ("expiry", ("implied_volatility",)),
    ("vol_surface", "local_volatility"): ("time", ("local_volatility", "implied_volatility")),
    ("hedging_lab", "frontier"): (  # 17.7a: over the rebalancing dates, a line per volatility
        "hedge",
        ("sd_pnl", "mean_cost", "leading_sd", "leading_cost"),
    ),
    ("hedging_lab", "distribution"): ("series", ("density",)),
}
"""(kind, table) -> the column grouping a long table and the columns drawn (17.1c, 17.2c):
the results' details chart them over the table's numeric index, one line per group."""

DATED_LONG_CHARTS: Mapping[tuple[str, str], str] = {
    ("backtest_lab", "weights"): "strategy",  # 22.10b: what each strategy held, month by month
    ("explain_lab", "rolling"): "portfolio",  # 22.19: a line per factor, with its interval
    ("explain_portfolio", "rolling"): "view",
    ("factor_premia", "cumulative"): "area",  # 22.22: a line per factor
}
"""(kind, table) -> the grouping column of a long table over dates: one line per group and
numeric column, the groups sharing their dates. The columns ``x_lower`` and ``x_upper`` are the
band around ``x``, not lines."""

CURVE_CHARTS: Mapping[tuple[str, str], tuple[str, str]] = {
    ("hedging_lab", "hedgers"): ("hedger", "sd_pnl"),  # 21.5: width against mean cost
    ("vol_surface", "mixing_prices"): ("contract", "value"),  # 21.6: over the mixing weight
}
"""(kind, table) -> the grouping column of a long table and the column drawn, for groups that
each have their own values of the numeric index: one line per group through its own points."""

WIDE_CHARTS: Mapping[tuple[str, str], tuple[str, ...]] = {
    ("option_pricing", "position"): ("value", "payoff_at_expiry", "profit_at_expiry"),  # 17.7c
    ("options_lab", "profile"): (  # 22.10c
        "profit_at_horizon",
        "net_profit_at_horizon",
        "profit_today",
    ),
}
"""(kind, table) -> the columns drawn of a table over a numeric index with no grouping column:
one line per column (a position across the spot, 17.7c)."""

LOG_AXES: frozenset[tuple[str, str]] = frozenset(
    {
        ("option_pricing", "convergence"),
        ("option_pricing", "step_bias"),
        ("hedging_lab", "frontier"),
    }
)
"""(kind, table) whose long chart runs over a logarithmic x axis (17.3b, 17.6c): steps and
paths that double; rebalancing dates that grow (17.7a)."""

MAIN_CHARTS: Mapping[str, MainChart] = {
    "future_lab": MainChart("fan_real", r"(?P<name>.+)_p50", _FAN, (_GOAL,)),
    "projection": MainChart("fan_real", r"P50", (Band("P25", "P75"), Band("P5", "P95")), (_GOAL,)),
    "history_lab": MainChart(
        "path",
        r"net(_real)?",
        references=(
            Reference("scalar", "depleted_on", "x", "The money ran out", "Patrimonio esaurito"),
        ),
    ),
    "asset_history": MainChart("growth", r".+"),
    "backtest": MainChart("values", r"(gross|net)"),
    "backtest_lab": MainChart("net_values", r".+"),  # a line per strategy (22.10b)
    "explain_lab": MainChart("growth", r".+"),  # a line per portfolio and the reference (22.19)
    "explain_portfolio": MainChart("growth", r".+"),
    "economy": MainChart(  # 22.22: an index from 100, or a share as it is
        "levels",
        r".+",
        references=tuple(
            Reference(
                "scalar", f"fall_{i}", "x", "The worst falls begin", "Iniziano le cadute peggiori"
            )
            for i in range(1, 6)
        ),
        or_table="shares",
    ),
    "portfolio_report": MainChart("twr", r"cumulative_twr"),
    "risk_report": MainChart(
        "var_backtest", r"return|var|es", markers="exceedance", flip=("var", "es")
    ),
    "option_pricing": MainChart("profiles", r"value|payoff_at_expiry", by="contract"),
    "options_lab": MainChart("profile", r"(net_)?profit_at_horizon|profit_today"),  # 22.10c
    "vol_surface": MainChart("surface", r"implied_volatility", by="expiry"),
    "hedging_lab": MainChart("distribution", r"density", by="series"),
    "fama_macbeth": MainChart("cumulative", r".+"),  # 13.2b: the slope is the premium
    "fama_macbeth_characteristics": MainChart("cumulative", r".+"),  # 19.3b: the same reading
}
"""Kind -> its main chart; kinds without a dated or long table have none."""


@dataclass(frozen=True)
class ChartPlan:
    """A main chart resolved on one run: its lines, their bands, references and markers."""

    table: str
    lines: tuple[str, ...]
    bands: Mapping[str, tuple[tuple[str, str], ...]]  # line -> (lower, upper) columns
    references: tuple[tuple[Reference, object], ...]  # with the run's value
    markers: str | None
    flip: tuple[str, ...]
    by: str | None = None


@dataclass(frozen=True)
class BarChart:
    """How a kind without a line over time is drawn: bars, copied from one table (note 22.22).

    A line of the chart is a value of ``category`` (a column, or the table's index). Its bars are
    the columns ``cells``, or, with ``by``, one column's cells for each value of ``by``. With
    ``pick`` the chart shows one value of that column at a time, the last one first when
    ``last_first``. ``where`` keeps some rows only, ``reference`` is a column with one value a
    page, drawn as a line, and ``worst_first`` puts the lowest bar's line on top.
    """

    table: str
    category: str
    cells: tuple[str, ...]
    by: str = ""
    pick: str = ""
    last_first: bool = False
    where: Mapping[str, str] = field(default_factory=dict)
    reference: str = ""
    worst_first: bool = False


BAR_CHARTS: Mapping[str, BarChart] = {
    "shock_lab": BarChart(
        "shocks", "shock", ("nominal_return",), by="candidate", worst_first=True
    ),
    "scenario_analysis": BarChart(
        "scenarios", "scenario", ("portfolio_return",), worst_first=True
    ),
    "construction_lab": BarChart(
        "risk", "block", ("weight", "volatility_share"), pick="portfolio"
    ),
    "factor_premia": BarChart("premia", "factor", ("premium",), by="area"),
    "optimisation": BarChart("weights", "asset", ("weight", "volatility_share")),
    "model_check": BarChart(
        "coverage", "method", ("observed",), by="horizon_years", pick="band", last_first=True,
        reference="nominal",
    ),
    "model_check_panel": BarChart(
        "coverage", "method", ("observed",), by="horizon_years", pick="band", last_first=True,
        where={"country": "all"}, reference="nominal",
    ),
}  # fmt: skip
"""Kind -> its bars; a kind is here or in :data:`MAIN_CHARTS`, never in both."""


@dataclass(frozen=True)
class BarPlan:
    """A bar chart resolved on one run: the rows it keeps, and its pages with the one to open."""

    chart: BarChart
    rows: pd.DataFrame
    pages: tuple[object, ...]  # the values of ``pick``, in the table's order; none without it
    opening: int = 0


def bar_plan(kind: str, frame: pd.DataFrame) -> BarPlan | None:
    """Return a kind's bars resolved on its table, or ``None`` when they cannot be drawn.

    They cannot when a column is missing, no row is left, or a page has two cells for one bar.
    """
    chart = BAR_CHARTS.get(kind)
    if chart is None:
        return None
    rows = frame.reset_index() if frame.index.name is not None else frame
    needed = {chart.category, *chart.cells, *chart.where}
    needed |= {c for c in (chart.by, chart.pick, chart.reference) if c}
    if not needed <= {str(c) for c in rows.columns}:
        return None
    for column, value in chart.where.items():
        rows = rows[rows[column].astype(str) == value]
    keys = [c for c in (chart.pick, chart.category, chart.by) if c]
    if rows.empty or rows.duplicated(keys).any():
        return None
    pages = tuple(dict.fromkeys(rows[chart.pick])) if chart.pick else ()
    opening = len(pages) - 1 if pages and chart.last_first else 0
    return BarPlan(chart, rows.reset_index(drop=True), pages, opening)


_Record = Mapping[str, Any]
_Rule = Callable[[_Record, Path], list[Headline]]


def _scalar(name: str) -> _Rule:
    def rule(record: _Record, folder: Path) -> list[Headline]:
        item = record["scalars"].get(name)
        label = scalar_label(name)
        if item is None or label is None:
            return []
        return [_headline(label, item["value"], str(item["tag"]))]

    return rule


def _scalars_matching(pattern: str) -> _Rule:
    def rule(record: _Record, folder: Path) -> list[Headline]:
        out = []
        for name in sorted(record["scalars"]):
            label = scalar_label(name)
            if re.fullmatch(pattern, name) and label is not None:
                item = record["scalars"][name]
                out.append(_headline(label, item["value"], str(item["tag"])))
        return out

    return rule


def _rows(
    table: str,
    column: str,
    names: tuple[str, ...],
    where: Mapping[str, str] | None = None,
    en: str = "{names}: {label}",
    it: str = "{names}: {label}",
) -> _Rule:
    """One headline per row of ``table``, named by its ``names`` cells and the column's label.

    ``en`` and ``it`` are templates: ``{names}`` is the row's ``names`` cells (blocks by their
    name), ``{label}`` the column's label in lower case, and any column of the row by its name.
    """

    def rule(record: _Record, folder: Path) -> list[Headline]:
        frame, tag = _table(record, folder, table)
        kind = str(record["experiment"]["kind"])
        if frame is None or column not in frame or not set(names) <= set(frame.columns):
            return []
        label = column_label(kind, table, column)
        assert label is not None  # every example column is labelled (test_kinds)
        out = []
        for _, row in frame.iterrows():
            if where and any(_text(row[k]) != v for k, v in where.items()):
                continue
            words = {}
            for language, template in (("en", en), ("it", it)):
                shown = ", ".join(_shown(kind, table, n, row[n], language) for n in names)
                cells = {str(c): _text(row[c]) for c in frame.columns}
                words[language] = template.format(
                    **cells, names=shown, label=label.text(language).lower()
                )
            out.append(Headline(words["en"], words["it"], _value(row[column]), label.unit, tag))
        return out

    return rule


def _worst(table: str, column: str, by: str | None, name: str, en: str, it: str) -> _Rule:
    """Pick the row with the lowest ``column`` (per ``by`` when given), named by its ``name``.

    The number shown is that row's own cell.
    """

    def rule(record: _Record, folder: Path) -> list[Headline]:
        frame, tag = _table(record, folder, table)
        kind = str(record["experiment"]["kind"])
        if frame is None or column not in frame or name not in frame:
            return []
        values = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.assign(_value=values)[values.notna()]
        groups = [frame] if by is None else [g for _, g in frame.groupby(by, sort=False)]
        label = column_label(kind, table, column)
        assert label is not None
        out = []
        for group in groups:
            row = group.iloc[int(np.argmin(group["_value"].to_numpy(dtype=float)))]
            words = {}
            for language, text in (("en", en), ("it", it)):
                what = _shown(kind, table, name, row[name], language)
                prefix = "" if by is None else f"{_shown(kind, table, by, row[by], language)}: "
                words[language] = f"{prefix}{text} ({what})"
            out.append(Headline(words["en"], words["it"], _value(row[column]), label.unit, tag))
        return out

    return rule


def _table(record: _Record, folder: Path, table: str) -> tuple[pd.DataFrame | None, str]:
    info = record["outputs"].get(f"{table}.csv")
    if info is None:
        return None, ""
    frame = pd.read_csv(folder / f"{table}.csv", keep_default_na=False, na_values=[""])
    return frame, str(info["tag"])


def _text(value: object) -> str:
    """Return a cell as text, whole numbers without their ``.0``."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _shown(kind: str, table: str, column: str, value: object, language: str) -> str:
    """Return a naming cell in ``language``: a block by its name, a text in words (22.17)."""
    label = column_label(kind, table, column)
    unit = Unit.TEXT if label is None else label.unit
    if isinstance(value, str) or unit in (Unit.BLOCK, Unit.NAME):
        return shown_value(kind, table, column, value, unit, language)
    return _text(value)


def _value(value: object) -> object:
    """Return a cell as a plain Python value (NumPy scalars become floats or ints)."""
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _headline(label: Label, value: object, tag: str) -> Headline:
    return Headline(label.en, label.it, value, label.unit, tag)


HEADLINES: Mapping[str, tuple[_Rule, ...]] = {
    "future_lab": (_scalars_matching(r".+_p_goal"),),
    "projection": (_scalar("p_goal"), _scalar("terminal_mean_real"), _scalar("p_depleted")),
    "option_pricing": (
        _scalar("contracts"),
        _scalar("checks_passed"),
        _scalar("checks_failed"),
    ),
    "options_lab": (  # 22.10c: after the fees, as the sentence above them
        _rows("summary", "cost", (), {"basis": "after_fees"}, "{label}", "{label}"),
        _rows("summary", "max_gain", (), {"basis": "after_fees"}, "{label}", "{label}"),
        _rows("summary", "max_loss", (), {"basis": "after_fees"}, "{label}", "{label}"),
        _rows("break_evens", "spot", (), {"basis": "after_fees"}, "Break-even", "Pareggio"),
        _scalar("checks_failed"),
    ),
    "hedging_lab": (
        _scalar("premium"),
        _scalar("finest_sd_pnl"),
        _scalar("finest_mean_cost"),
        _scalar("checks_failed"),
    ),
    "fama_macbeth_characteristics": (
        _scalar("log_size_tvalue"),
        _scalar("months"),
        _scalar("mean_r_squared"),
        _scalar("mean_portfolios"),
    ),
    "fama_macbeth": (
        _scalar("cross_sectional_r_squared"),
        _scalar("mean_absolute_pricing_error"),
        _scalar("grs_pvalue"),
        _scalar("months"),
    ),
    "vol_surface": (
        _scalar("quotes_used"),
        _scalar("expiries"),
        _scalar("checks_failed"),
        _scalar("local_volatility_refused"),
    ),
    "history_lab": (
        _scalar("net_annualised_return"),
        _scalar("net_real_annualised_return"),
        _scalar("net_max_drawdown"),
        _scalar("money_weighted_return"),
    ),
    "asset_history": (_rows("summary", "annualised_return", ("block",)),),
    "model_check": (
        _rows(
            "coverage",
            "observed",
            ("method",),
            where={"band": "90"},
            en="{names} ({horizon_years}-year horizon): the 90% band held",
            it="{names} (orizzonte {horizon_years} a.): la banda del 90 % ha contenuto",
        ),
    ),
    "model_check_panel": (
        _rows(
            "test",
            "observed",
            ("method",),
            en="{names} ({horizon_years}-year horizon): the {band}% band held",
            it="{names} (orizzonte {horizon_years} a.): la banda del {band} % ha contenuto",
        ),
        _scalar("p_value"),
    ),
    "shock_lab": (
        _worst("shocks", "nominal_return", "candidate", "shock", "worst shock", "shock peggiore"),
    ),
    "construction_lab": (
        _rows("portfolios", "annual_volatility", ("portfolio",), where={"source": "candidate"}),
    ),
    "explain_lab": (  # one number for each question asked (22.19)
        _rows("unexplained", "unexplained", ("portfolio",)),
        _rows(
            "attribution",
            "effect",
            ("portfolio",),
            {"part": "total"},
            "{names}: difference in return over the whole period",
            "{names}: differenza di rendimento su tutto il periodo",
        ),
        _rows(
            "difference",
            "sharpe_difference",
            ("portfolio",),
            None,
            "{names}: difference of the Sharpe ratios",
            "{names}: differenza degli indici di Sharpe",
        ),
        _rows("unexplained", "r_squared", ("portfolio",)),
    ),
    "explain_portfolio": (  # the same, and the two returns that never mix (22.19b)
        _rows("unexplained", "unexplained", ("view",)),
        _rows("attribution", "effect", ("part",), {"part": "total"}, "{names}", "{names}"),
        _rows(
            "difference",
            "sharpe_difference",
            (),
            None,
            "Difference of the Sharpe ratios",
            "Differenza degli indici di Sharpe",
        ),
        _scalar("twr_total"),
        _scalar("mwr"),
    ),
    "economy": (
        _rows(
            "summary",
            "change_1y",
            ("line",),
            None,
            "{names}: change in a year",
            "{names}: variazione in un anno",
        ),
        _rows(
            "summary",
            "latest_share",
            ("line",),
            None,
            "{names}: last value",
            "{names}: ultimo valore",
        ),
    ),
    "factor_premia": (_scalar("averages"), _scalar("significant_averages")),
    "backtest_lab": (
        _rows("summary", "net_return", ("strategy",)),
        _scalar("deflated_probability"),
    ),
    "backtest": (
        _scalar("net_annualised_return"),
        _scalar("net_max_drawdown"),
        _scalar("gross_annualised_return"),
        _scalar("annual_turnover"),
    ),
    "portfolio_report": (_scalar("twr_total"), _scalar("end_value"), _scalar("critical_findings")),
    "risk_report": (
        _scalar("volatility_annual"),
        # Only with [parameters.garch] (design note 16.2): next period's volatility and VaR.
        _scalar("garch_next_volatility_annual"),
        _rows("var_es", "var", (), {"method": "garch"}, "GARCH: {label}", "GARCH: {label}"),
        # Only with [parameters.copula] (design note 16.3): the closest pair's joint crash,
        # counted and as a Gaussian copula has it.
        _scalar("copula_joint_crash_counted"),
        _scalar("copula_joint_crash_gaussian"),
        # Only with [parameters.regimes] (design note 16.4): today's turbulent probability.
        _scalar("regime_turbulent_probability"),
        # Only with [parameters.evt] (design note 16.1): the tail fits' VaR and ES.
        _rows("var_es", "var", (), {"method": "evt"}, "EVT: {label}", "EVT: {label}"),
        _rows("var_es", "es", (), {"method": "evt"}, "EVT: {label}", "EVT: {label}"),
        _scalar("backtest_exceedances"),
        _rows(
            "var_es",
            "var",
            (),
            {"method": "evt_filtered"},
            "Filtered EVT: {label}",
            "EVT filtrato: {label}",
        ),
        _scalar("effective_number_of_bets"),
    ),
    "scenario_analysis": (
        _worst(
            "scenarios",
            "portfolio_return",
            None,
            "scenario",
            "Worst scenario",
            "Scenario peggiore",
        ),
    ),
    "optimisation": (
        _scalar("mean_return_annual"),
        _scalar("volatility_annual"),
        _scalar("effective_number_of_bets"),
    ),
}
"""Kind -> how to pick its headline numbers; studies and other kinds have none."""


def headlines(output_dir: Path) -> list[Headline]:
    """Return a finished run's headline numbers, at most :data:`MAX_HEADLINES`."""
    record = json.loads((Path(output_dir) / "record.json").read_text(encoding="utf-8"))
    if record.get("status") != "success":
        return []
    rules = HEADLINES.get(str(record["experiment"]["kind"]), ())
    found = [h for rule in rules for h in rule(record, Path(output_dir))]
    return [h for h in found if _real(h.value)][:MAX_HEADLINES]


def _real(value: object) -> bool:
    """Leave out a missing number (a candidate with no goal, say)."""
    return not (isinstance(value, float) and math.isnan(value))


def main_chart(kind: str, frame: pd.DataFrame) -> list[str] | None:
    """Return the columns of ``frame`` a kind's main chart draws, or ``None`` without one."""
    chart = MAIN_CHARTS.get(kind)
    if chart is None:
        return None
    columns = [str(c) for c in frame.columns if re.fullmatch(chart.columns, str(c))]
    return columns or None


def chart_plan(kind: str, frame: pd.DataFrame, record: Mapping[str, Any]) -> ChartPlan | None:
    """Return a kind's main chart resolved on one run's table and record, or ``None``.

    A band is kept only when both its columns are in the table; a reference only when the run
    has its value; markers only when their column is there. Every value is the run's own.
    """
    chart = MAIN_CHARTS.get(kind)
    lines = main_chart(kind, frame)
    if chart is None or lines is None:
        return None
    present = {str(c) for c in frame.columns}
    bands = {}
    for line in lines:
        match = re.fullmatch(chart.columns, line)
        assert match is not None  # main_chart matched it
        name = match.groupdict().get("name") or ""
        edges = tuple((b.lower.format(name=name), b.upper.format(name=name)) for b in chart.bands)
        bands[line] = tuple(e for e in edges if e[0] in present and e[1] in present)
    references = []
    for reference in chart.references:
        value = _reference_value(reference, record)
        if value is not None:
            references.append((reference, value))
    markers = chart.markers if chart.markers in present else None
    flip = tuple(c for c in chart.flip if c in lines)
    written = [str(name).removesuffix(".csv") for name in record.get("outputs", {})]
    table = chart.table_of(written) or chart.table
    return ChartPlan(table, tuple(lines), bands, tuple(references), markers, flip,
                     chart.by)  # fmt: skip


def _reference_value(reference: Reference, record: Mapping[str, Any]) -> object:
    if reference.source == "scalar":
        entry = record.get("scalars", {}).get(reference.key)
        return entry.get("value") if isinstance(entry, Mapping) else None
    node: object = record.get("config", {}).get("content", {}).get("parameters", {})
    for step in reference.key.split("."):
        node = node.get(step) if isinstance(node, Mapping) else None
    return node
