"""Charts over a numeric axis, from long tables (design note 17.1, step 17.1c), without Qt."""

from __future__ import annotations

import pandas as pd
import pytest

from qrlab.experiments.labels import Unit
from qrlab_app.charts import ChartModel


def _long(spots: list[float] | None = None, put_spots: list[float] | None = None) -> pd.DataFrame:
    """Two contracts over three spots, as ``profiles`` writes them (by hand)."""
    calls = spots or [90.0, 100.0, 110.0]
    puts = put_spots or calls
    frame = pd.DataFrame(
        {
            "spot": [*calls, *puts],
            "contract": ["call"] * len(calls) + ["put"] * len(puts),
            "value": [2.0, 6.0, 12.5, 11.0, 5.0, 1.5][: len(calls) + len(puts)],
            "payoff_at_expiry": [0.0, 0.0, 10.0, 10.0, 0.0, 0.0][: len(calls) + len(puts)],
        }
    )
    return frame.set_index("spot")


def test_a_long_table_becomes_one_line_per_contract_and_column() -> None:
    names = {"value": "Model value today", "payoff_at_expiry": "Payoff at expiry"}
    chart = ChartModel.from_long(
        _long(), "contract", ("value", "payoff_at_expiry"), names, x_name="Spot", x_unit=Unit.MONEY
    )
    assert chart is not None
    assert chart.dates == ()
    assert chart.numbers == (90.0, 100.0, 110.0)
    assert chart.numeric
    assert chart.columns == (
        "Call · Model value today",
        "Call · Payoff at expiry",
        "Put · Model value today",
        "Put · Payoff at expiry",
    )
    assert chart.series["Put · Model value today"] == (11.0, 5.0, 1.5)
    assert chart.groups == (0, 0, 1, 1)  # one colour per contract
    assert chart.dashed == ("Call · Payoff at expiry", "Put · Payoff at expiry")
    assert chart.shown_at_first == chart.columns  # the first two contracts
    assert chart.series["Call · Payoff at expiry"] == (0.0, 0.0, 10.0)


def test_the_readout_copy_and_nearest_spot_on_a_numeric_axis() -> None:
    chart = ChartModel.from_long(_long(), "contract", ("value",), {}, x_name="Spot",
                                 x_unit=Unit.MONEY, unit=Unit.MONEY)  # fmt: skip
    assert chart is not None
    assert chart.nearest_x(103.0) == 1
    assert chart.nearest_x(105.0) == 1  # the earlier one on a tie
    assert chart.nearest_x(1e6) == 2
    assert chart.readout(2, ["Call · value", "Put · value"], "en") == (
        "Spot 110.00  ·  Call · value: 12.50  ·  Put · value: 1.50"
    )
    assert (
        chart.table_text(["Call · value"])
        == "Spot\tCall · value\n90.0\t2.0\n100.0\t6.0\n110.0\t12.5\n"
    )
    assert chart.reference_date("2026") is None  # no dates on this axis


@pytest.mark.parametrize(
    ("frame", "why"),
    [
        (_long(put_spots=[90.0, 100.0, 120.0]), "the contracts have different spots"),
        (_long(spots=[100.0, 90.0, 110.0]), "unsorted spots"),
        (_long().iloc[[0, 3]], "a single spot"),
        (_long().rename(index=str), "an index that is not numbers"),
        (_long().assign(extra="x"), "two text columns"),
        (_long().drop(columns="contract"), "no column to group by"),
    ],
)
def test_what_is_not_a_long_chart(frame: pd.DataFrame, why: str) -> None:
    assert ChartModel.from_long_frame(frame) is None, why


def test_any_long_table_is_drawn_with_its_numeric_columns() -> None:
    chart = ChartModel.from_long_frame(_long())
    assert chart is not None
    assert chart.columns == ("Call · value", "Call · payoff_at_expiry", "Put · value",
                             "Put · payoff_at_expiry")  # fmt: skip
    assert chart.x_name == "spot"


def test_a_wide_dated_table_is_still_not_long() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0]}, index=["2026-01-31", "2026-02-28"])
    assert ChartModel.from_long_frame(frame) is None
    chart = ChartModel.from_frame(frame)
    assert chart is not None
    assert not chart.numeric


def test_no_columns_and_no_rows_give_no_chart() -> None:
    assert ChartModel.from_long(_long(), "contract", (), {}, x_name="Spot") is None
    empty = _long().iloc[:0]
    assert ChartModel.from_long(empty, "contract", ("value",), {}, x_name="Spot") is None


def test_a_long_chart_opens_on_its_first_two_groups() -> None:
    frame = pd.DataFrame(
        {"contract": [n for n in "abc" for _ in range(2)], "value": [1.0, 2.0] * 3},
        index=[1.0, 2.0] * 3,
    )
    chart = ChartModel.from_long_frame(frame)
    assert chart is not None
    assert chart.shown_at_first == ("A · value", "B · value")


def test_a_table_is_charted_only_as_its_kind_declares() -> None:
    long = _long().rename_axis("spot")
    chart = ChartModel.for_table("option_pricing", "profiles", long, "en")
    assert chart is not None
    assert chart.x_name == "Spot"
    assert chart.columns == ("Call · Model value today", "Call · Payoff at expiry",
                             "Put · Model value today", "Put · Payoff at expiry")  # fmt: skip
    assert (chart.unit, chart.x_unit) == (Unit.MONEY, Unit.MONEY)
    assert ChartModel.for_table("history_lab", "rolling", long, "en") is None  # not declared
    assert (
        ChartModel.for_table("option_pricing", "profiles", long.drop(columns="contract"), "en")
        is None
    )
    empty = long.assign(value=float("nan"), payoff_at_expiry=float("nan"))
    assert ChartModel.for_table("option_pricing", "profiles", empty, "en") is None
    unnamed = ChartModel.for_table("option_pricing", "profiles", long.rename_axis(None), "en")
    assert unnamed is not None
    assert unnamed.x_name == ""


def test_a_convergence_chart_runs_over_a_log_axis() -> None:
    """17.3b: paths and steps double, so ``convergence`` is drawn on a logarithmic x axis."""
    frame = pd.DataFrame(
        {"contract": ["call"] * 3, "value": [10.6, 10.5, 10.45], "reference": [10.45] * 3,
         "lower": [10.1, 10.2, 10.3], "upper": [11.1, 10.8, 10.6]},
        index=pd.Index([1024, 2048, 4096], name="paths"),
    )  # fmt: skip
    chart = ChartModel.for_table("option_pricing", "convergence", frame, "en")
    assert chart is not None
    assert chart.log_x
    assert chart.columns == tuple(chart.series)
    assert chart.columns[:2] == ("Call · Value at these steps", "Call · Closed form")
    assert chart.dashed == chart.columns[1:]
    trees = frame.drop(columns=["lower", "upper"]).rename_axis("steps")
    tree_chart = ChartModel.for_table("option_pricing", "convergence", trees, "en")
    assert tree_chart is not None
    assert tree_chart.log_x
    profiles = ChartModel.for_table("option_pricing", "profiles", _long().rename_axis("spot"), "en")
    assert profiles is not None
    assert not profiles.log_x


def _wide(spots: list[float]) -> pd.DataFrame:
    """Return a position over the spot, as ``position`` writes it (by hand: a 90/110 collar)."""
    frame = pd.DataFrame({
        "spot": spots,
        "value": [91.0, 98.0, 108.0][: len(spots)],
        "payoff_at_expiry": [90.0, 100.0, 110.0][: len(spots)],
        "profit_at_expiry": [-8.0, 2.0, 12.0][: len(spots)],
    })  # fmt: skip
    return frame.set_index("spot")


def test_a_wide_table_is_one_line_per_column_copied() -> None:
    chart = ChartModel.from_wide(_wide([80.0, 100.0, 120.0]), ("value", "payoff_at_expiry"),
                                 {"value": "Value today"}, x_name="Spot")  # fmt: skip
    assert chart is not None
    assert chart.numeric
    assert chart.numbers == (80.0, 100.0, 120.0)
    assert chart.columns == ("Value today", "payoff_at_expiry")
    assert chart.series["payoff_at_expiry"] == (90.0, 100.0, 110.0)
    assert chart.x_name == "Spot"
    plain = ChartModel.from_wide(_wide([80.0, 100.0, 120.0]), ("value", "absent"))
    assert plain is not None
    assert plain.columns == ("value",)
    assert plain.x_name == "spot"


def test_a_wide_table_that_cannot_be_drawn() -> None:
    assert ChartModel.from_wide(_wide([100.0, 80.0, 120.0]), ("value",)) is None  # unsorted
    assert ChartModel.from_wide(_wide([80.0, 80.0, 120.0]), ("value",)) is None  # repeated
    assert ChartModel.from_wide(_wide([80.0]), ("value",)) is None  # one row
    assert ChartModel.from_wide(_wide([80.0, 100.0]), ("absent",)) is None
    dated = _wide([80.0, 100.0]).set_axis(["2026-01-01", "2026-02-01"])
    assert ChartModel.from_wide(dated, ("value",)) is None  # not numbers


def test_the_results_draw_the_position_over_the_spot() -> None:
    chart = ChartModel.for_table("option_pricing", "position", _wide([80.0, 100.0, 120.0]), "en")
    assert chart is not None
    assert chart.columns == ("Value today", "Payoff at expiry", "Profit at expiry, at face value")
    assert (
        ChartModel.for_table("option_pricing", "position_summary", _wide([80.0, 100.0]), "en")
        is None
    )
