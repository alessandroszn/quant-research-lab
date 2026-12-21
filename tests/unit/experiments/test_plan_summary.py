"""Tests of the plan's summary for the forms: the period's unit and the sums of the flows."""

from __future__ import annotations

import pytest

from qrlab.experiments.plan_summary import flow_totals, period_unit


def _flow(kind: str, amount: float, first: int, last: int) -> dict[str, object]:
    return {"kind": kind, "amount": amount, "first": first, "last": last, "indexed": True}


def test_the_period_is_the_blocks_frequency() -> None:
    assert period_unit(["developed_equity", "euro_gov_10y", "euro_cash"]) == "months"
    # The JST blocks are annual (Jordà-Schularick-Taylor): a period is a year.
    assert period_unit(["jst_equity_ita", "jst_bills_ita"]) == "years"
    # Mixed, unknown, empty or not a list: no unit is claimed.
    assert period_unit(["developed_equity", "jst_equity_ita"]) is None
    assert period_unit(["no_such_block"]) is None
    assert period_unit([]) is None
    assert period_unit("developed_equity") is None


def test_the_sums_by_hand() -> None:
    # 250 a period for periods 0..239: 240 payments, 60,000. 1,000 for 0..9: 10,000 out.
    flows = [_flow("contribution", 250.0, 0, 239), _flow("withdrawal", 1000.0, 0, 9)]
    assert flow_totals(flows) == (60_000.0, 10_000.0, 240, 10)
    # Two contributions add up; a single period counts once.
    flows = [_flow("contribution", 100.0, 5, 5), _flow("contribution", 50.0, 0, 3)]
    assert flow_totals(flows) == (300.0, 0.0, 5, 0)
    assert flow_totals([]) == (0.0, 0.0, 0, 0)


@pytest.mark.parametrize(
    "flows",
    [
        None,
        "flows",
        [{"kind": "contribution", "amount": 1.0, "first": 0}],  # no last
        [_flow("deposit", 1.0, 0, 1)],  # not a kind
        [_flow("contribution", 1.0, 3, 2)],  # last before first
        [_flow("contribution", -1.0, 0, 1)],
        [{**_flow("contribution", 1.0, 0, 1), "first": 0.5}],
        [{**_flow("contribution", 1.0, 0, 1), "amount": True}],
        [{**_flow("contribution", 1.0, 0, 1), "amount": float("nan")}],
    ],
)
def test_what_cannot_be_summed_says_none(flows: object) -> None:
    assert flow_totals(flows) is None
