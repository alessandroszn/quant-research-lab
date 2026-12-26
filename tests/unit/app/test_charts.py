"""Which tables are charts, and the chart's readout (design note 12.3b), without Qt."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd
import pytest

from qrlab_app.charts import MAX_LINES, ChartModel


def _frame(index: Sequence[object], **columns: Sequence[object]) -> pd.DataFrame:
    return pd.DataFrame(columns, index=list(index))


DATES = ["2026-01-31", "2026-02-28", "2026-03-31"]


def test_a_dated_table_is_a_chart() -> None:
    frame = _frame(DATES, gross=[100.0, 101.5, 99.0], net=[100.0, 101.0, float("nan")])
    chart = ChartModel.from_frame(frame)
    assert chart is not None
    assert chart.dates == (date(2026, 1, 31), date(2026, 2, 28), date(2026, 3, 31))
    assert chart.columns == ("gross", "net")
    assert chart.series["gross"] == (100.0, 101.5, 99.0)
    assert chart.shown_at_first == ("gross", "net")


@pytest.mark.parametrize(
    ("index", "why"),
    [
        ([0, 1, 2], "row numbers parse as dates in pandas, not here"),
        (["2026-01-31 00:00:00", "2026-02-28 00:00:00", "2026-03-31 00:00:00"], "times"),
        (["2026-02-28", "2026-01-31", "2026-03-31"], "unsorted"),
        (["2026-01-31", "2026-01-31", "2026-03-31"], "duplicated"),
        (["2026-01-31", "2026-02-30", "2026-03-31"], "not a calendar date"),
        (["equity", "bonds", "cash"], "names"),
    ],
)
def test_what_is_not_a_chart(index: Sequence[object], why: str) -> None:
    assert ChartModel.from_frame(_frame(index, x=[1.0, 2.0, 3.0])) is None, why


def test_one_row_or_no_numbers_is_not_a_chart() -> None:
    assert ChartModel.from_frame(_frame(["2026-01-31"], x=[1.0])) is None
    text_only = _frame(DATES, side=["buy", "sell", "buy"], done=[True, False, True])
    assert ChartModel.from_frame(text_only) is None  # text and booleans are not lines
    mixed = _frame(DATES, side=["buy", "sell", "buy"], units=[3, 4, 5], done=[True, True, False])
    chart = ChartModel.from_frame(mixed)
    assert chart is not None
    assert chart.columns == ("units",)


def test_at_most_eight_lines_at_first() -> None:
    columns = {f"asset_{n:02d}": [0.1, 0.1, 0.1] for n in range(11)}
    chart = ChartModel.from_frame(_frame(DATES, **columns))
    assert chart is not None
    assert len(chart.columns) == 11
    assert chart.shown_at_first == tuple(f"asset_{n:02d}" for n in range(MAX_LINES))


def test_the_nearest_date() -> None:
    chart = ChartModel.from_frame(_frame(DATES, x=[1.0, 2.0, 3.0]))
    assert chart is not None
    assert chart.nearest(date(2025, 12, 1)) == 0  # before the first
    assert chart.nearest(date(2027, 1, 1)) == 2  # after the last
    assert chart.nearest(date(2026, 2, 28)) == 1  # on a date
    assert chart.nearest(date(2026, 2, 10)) == 0  # 10 days after Jan 31, 18 before Feb 28
    assert chart.nearest(date(2026, 3, 16)) == 2  # 16 days after Feb 28, 15 before Mar 31
    assert chart.nearest(date(2026, 2, 14)) == 0  # 14 and 14: the earlier date


def test_the_readout_in_both_languages() -> None:
    frame = _frame(DATES, gross=[100000.0, 101.5, 99.0], net=[100.0, 0.0123456789, float("nan")])
    chart = ChartModel.from_frame(frame)
    assert chart is not None
    assert chart.readout(0, ["gross", "net"], "en") == "2026-01-31  ·  gross: 100,000  ·  net: 100"
    assert chart.readout(1, ["gross", "net"], "it") == (
        "28/02/2026  ·  gross: 101,5  ·  net: 0,0123457"
    )
    assert chart.readout(2, ["net"], "en") == "2026-03-31  ·  net: \u2014"  # a gap in the line
    assert chart.readout(2, [], "en") == "2026-03-31"


# ------------------------------------------------------------------- main charts (14.6b, R8)
def _fan() -> pd.DataFrame:
    return _frame(
        DATES,
        a_p5=[90.0, 85.0, 80.0], a_p25=[95.0, 96.0, 97.0], a_p50=[100.0, 102.0, 104.0],
        a_p75=[105.0, 108.0, 111.0], a_p95=[110.0, 120.0, 130.0],
    )  # fmt: skip


def test_a_main_chart_from_its_plan() -> None:
    from qrlab.experiments.headlines import chart_plan
    from qrlab.experiments.labels import Unit

    frame = _fan()
    plan = chart_plan(
        "future_lab", frame, {"config": {"content": {"parameters": {"goal_real": 103}}}}
    )
    assert plan is not None
    chart = ChartModel.from_plan(frame, plan, {"a_p50": "a, median"}, unit=Unit.MONEY,
                                 markers_label="", references=[("y", "Goal", 103)])  # fmt: skip
    assert chart is not None
    assert chart.columns == ("a, median",)  # the band edges are not lines of their own
    assert chart.bands["a, median"] == (
        ((95.0, 96.0, 97.0), (105.0, 108.0, 111.0)),
        ((90.0, 85.0, 80.0), (110.0, 120.0, 130.0)),
    )
    assert chart.references == (("y", "Goal", 103),)
    # The readout gives the widest band, as written, in the chart's unit.
    dash = "\N{EN DASH}"
    expected = f"28/02/2026  ·  a, median: 102,00 [85,00 {dash} 120,00]"
    assert chart.readout(1, ["a, median"], "it") == expected
    assert chart.table_text(["a, median"]) == (
        "date\ta, median\n2026-01-31\t100.0\n2026-02-28\t102.0\n2026-03-31\t104.0\n"
    )


def test_flipped_lines_and_markers() -> None:
    from qrlab.experiments.headlines import chart_plan

    columns: dict[str, Sequence[object]] = {
        "return": [0.01, -0.05, 0.02], "var": [0.03, 0.03, 0.03],
        "exceedance": [False, True, False],
    }  # fmt: skip
    frame = _frame(DATES, **columns)
    plan = chart_plan("risk_report", frame, {})
    assert plan is not None
    chart = ChartModel.from_plan(frame, plan, {"return": "Return", "var": "VaR"}, unit=None,
                                 markers_label="Loss beyond the VaR", references=[])  # fmt: skip
    assert chart is not None
    assert chart.columns == ("Return", "\N{MINUS SIGN}VaR")  # said as drawn
    assert chart.series["\N{MINUS SIGN}VaR"] == (-0.03, -0.03, -0.03)
    assert chart.markers == (False, True, False)
    assert chart.markers_label == "Loss beyond the VaR"
    assert chart.value_text(0.5, "en") == "0.5"  # no unit: as the table writes it
    undated = _frame(["a", "b"], **{"return": [1.0, 2.0], "var": [1.0, 1.0]})
    assert ChartModel.from_plan(undated, plan, {}, unit=None, markers_label="",
                                references=[]) is None  # fmt: skip


def test_reference_dates() -> None:
    chart = ChartModel.from_frame(_frame(["1936-12-31", "1937-12-31"], x=[1.0, 0.0]))
    assert chart is not None
    assert chart.reference_date("1937") == date(1937, 12, 31)  # a year: its first date
    assert chart.reference_date("1936-12-31") == date(1936, 12, 31)
    assert chart.reference_date(1950) is None


def test_weights_of_several_strategies_over_the_same_dates() -> None:
    dates = ["2026-01-31", "2026-02-28"]
    frame = pd.DataFrame(
        {
            "strategy": ["calm", "calm", "trend", "trend"],
            "stocks": [0.6, 0.5, 0.7, 0.0],
            "bonds": [0.4, 0.5, 0.0, 0.0],
            "cash": [0.0, 0.0, 0.3, 1.0],
        },
        index=dates * 2,
    )
    chart = ChartModel.for_table("backtest_lab", "weights", frame, "en")
    assert chart is not None
    # bonds never held by trend, cash never by calm: no line for them
    assert chart.columns == ("Calm · Stocks", "Calm · Bonds", "Trend · Stocks", "Trend · Cash")
    assert chart.series["Trend · Cash"] == (0.3, 1.0)
    assert chart.shown_at_first == ("Calm · Stocks", "Calm · Bonds")
    assert [day.isoformat() for day in chart.dates] == dates

    other = frame.set_axis([*dates, "2026-01-31", "2026-03-31"])
    assert ChartModel.from_dated_long(other, "strategy", {}) is None  # other dates
    assert ChartModel.from_dated_long(frame, "nothing", {}) is None
    assert (
        ChartModel.from_dated_long(frame.assign(stocks=0.0, bonds=0.0, cash=0.0), "strategy", {})
        is None
    )
    assert ChartModel.from_dated_long(frame.reset_index(drop=True), "strategy", {}) is None


def test_a_table_with_intervals_is_drawn_with_bands() -> None:
    """Design note 22.19: the moving sensitivities, a line per factor with its interval."""
    index = pd.Index(["2020-01-31", "2020-02-29"], name="date")
    one = pd.DataFrame(
        {"portfolio": "mine", "market": [0.5, 0.6], "market_lower": [0.4, 0.5],
         "market_upper": [0.6, 0.7], "euro_gov_10y": [0.2, 0.3], "euro_gov_10y_lower": [0.1, 0.2],
         "euro_gov_10y_upper": [0.3, 0.4], "size": [0.0, 0.1], "size_lower": [-0.1, 0.0],
         "size_upper": [0.1, 0.2]},
        index=index,
    )  # fmt: skip
    chart = ChartModel.for_table("explain_lab", "rolling", one, "it")
    assert chart is not None
    bonds = "Titoli di Stato in euro, 10 anni"
    assert chart.columns == ("Mercato azionario", bonds, "Dimensione")
    assert chart.bands["Mercato azionario"] == (((0.4, 0.5), (0.6, 0.7)),)
    assert chart.opening == ("Mercato azionario", bonds)  # two bands at first
    two = pd.concat([one, one.assign(portfolio="other", market=[0.8, 0.9])])
    chart = ChartModel.for_table("explain_lab", "rolling", two, "en")
    assert chart is not None
    assert chart.columns[0] == "Mine \N{MIDDLE DOT} Share market"
    assert chart.series["Other \N{MIDDLE DOT} Share market"] == (0.8, 0.9)
    assert len(chart.bands) == 6
