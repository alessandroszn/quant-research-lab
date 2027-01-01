"""Bars for the kinds without a line over time, and what helps after a failure (22.22)."""

from __future__ import annotations

import pandas as pd
import pytest

from qrlab.experiments.failures import HELPS, failure_help
from qrlab.experiments.headlines import BAR_CHARTS, MAIN_CHARTS, bar_plan
from qrlab.experiments.kinds import KINDS


def _coverage() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "method": ["a", "a", "b", "b", "a"],
            "horizon_years": [1, 1, 1, 1, 1],
            "band": [50.0, 90.0, 50.0, 90.0, 90.0],
            "nominal": [0.5, 0.9, 0.5, 0.9, 0.9],
            "observed": [0.4, 0.8, 0.6, 0.95, 0.1],
            "country": ["all", "all", "all", "all", "ITA"],
        }
    )


def test_a_kind_has_one_main_chart_at_most() -> None:
    assert not set(BAR_CHARTS) & set(MAIN_CHARTS)
    assert set(BAR_CHARTS) <= set(KINDS)


def test_the_rows_and_the_pages_of_a_plan() -> None:
    plan = bar_plan("model_check_panel", _coverage())
    assert plan is not None
    assert plan.pages == (50.0, 90.0)
    assert plan.opening == 1  # the widest band
    assert plan.rows["observed"].tolist() == [0.4, 0.8, 0.6, 0.95]  # Italy's row is left out


def test_a_table_that_cannot_be_drawn() -> None:
    frame = _coverage()
    assert bar_plan("history_lab", frame) is None  # a line over time
    assert bar_plan("model_check_panel", frame.drop(columns="observed")) is None
    assert bar_plan("model_check_panel", frame[frame["country"] == "ITA"]) is None  # no row left
    assert bar_plan("model_check", frame) is None  # two cells for one bar: a at 90, twice


def test_the_index_may_hold_the_names() -> None:
    frame = pd.DataFrame({"weight": [0.4, 0.6], "volatility_share": [0.9, 0.1]},
                         index=pd.Index(["shares", "bonds"], name="asset"))  # fmt: skip
    plan = bar_plan("optimisation", frame)
    assert plan is not None
    assert plan.rows["asset"].tolist() == ["shares", "bonds"]
    assert plan.pages == ()


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("LedgerError: C:/x/trials.jsonl: line 3 cannot be read, so the configurations tried "
         "cannot be counted; repair the ledger", "ledger"),
        ("ValidationError: [inputs] for history_lab: the chosen blocks need ['hicp']", "data"),
        ("ValidationError: missing source data ['eurofxref-hist']", "data"),
        ("ValidationError: input ff: C:\\ws\\data\\raw\\ken french\\x.zip does not exist", "data"),
        ("ValidationError: input prices.a: C:\\ws\\inputs\\a.csv does not exist", "files"),
        ("ValidationError: jst_bills_ita: no value for 1872; whole from 1922 on", "settings"),
    ],
)  # fmt: skip
def test_what_helps_after_a_failure(reason: str, expected: str) -> None:
    assert failure_help(reason) == expected
    assert expected in HELPS
