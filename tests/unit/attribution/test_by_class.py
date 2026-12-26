"""Attribution by asset class with the currency apart (hand values from design note 22.19, C).

One month. Portfolio: 50 % small companies, 30 % bonds, 20 % gold; reference: 60 % world shares,
40 % bonds. Local returns: world 2 %, small 4 %, bonds 1 %, gold 3 %; the dollar gains 1 %, bonds
are in euro. Local totals: 2.9 % and 1.6 %. In points: shares -0.040 by weight and +1.000 by
choice, bonds +0.060, gold +0.280, currency 0.5 * 1.04 + 0.2 * 1.03 - 0.6 * 1.02 = +0.114. The sum
is 1.414 = 3.626 - 2.212.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qrlab.attribution import ClassAttribution, attribute_by_class
from qrlab.core.errors import AlignmentError, ValidationError

ASSETS = ["world", "small", "bonds", "gold"]
CLASSES = {"world": "equity", "small": "equity", "bonds": "bonds", "gold": "gold"}
CURRENCIES = {"world": "USD", "small": "USD", "bonds": "EUR", "gold": "USD"}


def _frame(*rows: list[float]) -> pd.DataFrame:
    index = pd.date_range("2025-01-31", periods=len(rows), freq="ME")
    return pd.DataFrame(list(rows), index=index, columns=ASSETS)


WP = _frame([0.0, 0.5, 0.3, 0.2])
WB = _frame([0.6, 0.0, 0.4, 0.0])
LOCAL = _frame([0.02, 0.04, 0.01, 0.03])
DOLLAR = _frame([0.01, 0.01, 0.0, 0.01])


def _run(**changes: object) -> ClassAttribution:
    kwargs: dict[str, object] = {
        "portfolio_weights": WP,
        "benchmark_weights": WB,
        "local_returns": LOCAL,
        "exchange_returns": DOLLAR,
        "classes": CLASSES,
        "currencies": CURRENCIES,
        "portfolio_cost": 0.0,
        "benchmark_cost": 0.0,
    }
    return attribute_by_class(**{**kwargs, **changes})  # type: ignore[arg-type]


def test_the_hand_example() -> None:
    result = _run()
    totals = result.totals
    assert totals["weights", "equity"] == pytest.approx(-0.00040, abs=1e-15)
    assert totals["choices", "equity"] == pytest.approx(0.01000, abs=1e-15)
    assert totals["weights", "bonds"] == pytest.approx(0.00060, abs=1e-15)
    assert totals["choices", "bonds"] == pytest.approx(0.0, abs=1e-15)
    assert totals["weights", "gold"] == pytest.approx(0.00280, abs=1e-15)
    assert totals["choices", "gold"] == pytest.approx(0.0, abs=1e-15)
    assert totals["currency", "USD"] == pytest.approx(0.00114, abs=1e-15)
    assert totals["currency", "EUR"] == 0.0
    assert result.portfolio_return == pytest.approx(0.03626, abs=1e-15)
    assert result.benchmark_return == pytest.approx(0.02212, abs=1e-15)
    assert result.active_return == pytest.approx(0.01414, abs=1e-15)
    assert totals.sum() == pytest.approx(result.active_return, abs=1e-15)


def test_costs_have_a_line_of_their_own() -> None:
    """By hand: 0.1 % a month on 1.03626 and 0.05 % on 1.02212: -0.103626 + 0.051106 points."""
    result = _run(portfolio_cost=0.001, benchmark_cost=0.0005)
    assert result.totals["costs", ""] == pytest.approx(-0.00052520, abs=1e-15)
    assert result.portfolio_return == pytest.approx(1.03626 * 0.999 - 1, abs=1e-15)
    assert result.totals.sum() == pytest.approx(result.active_return, abs=1e-15)
    assert ("costs", "") not in _run().totals.index  # none typed, none shown


def test_a_class_only_the_reference_holds_goes_to_the_weights() -> None:
    """The mirror of gold in the hand example: swap the two sides."""
    result = _run(portfolio_weights=WB, benchmark_weights=WP)
    # By hand: the reference's local total is 2.9 %; gold: (0 - 0.2)(3 - 2.9) = -0.020 points.
    assert result.totals["weights", "gold"] == pytest.approx(-0.00020, abs=1e-15)
    assert result.totals["choices", "gold"] == 0.0
    assert result.active_return == pytest.approx(-0.01414, abs=1e-15)


def test_the_parts_add_up_over_many_random_months(rng: np.random.Generator) -> None:
    n = 120
    index = pd.date_range("2010-01-31", periods=n, freq="ME")

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=index, columns=ASSETS)

    exchange = np.outer(rng.normal(0.0, 0.03, n), [1.0, 1.0, 0.0, 1.0])
    wp = rng.dirichlet(np.ones(4), n)
    wp[::7] = [0.0, 0.0, 1.0, 0.0]  # months without a class on one side
    result = _run(
        portfolio_weights=frame(wp),
        benchmark_weights=frame(rng.dirichlet(np.ones(4), n)),
        local_returns=frame(rng.normal(0.005, 0.05, (n, 4))),
        exchange_returns=frame(exchange),
        portfolio_cost=0.0004,
        benchmark_cost=0.0001,
    )
    gap = result.portfolio_returns - result.benchmark_returns
    by_month = result.by_period.sum(axis=1)
    assert np.abs(by_month - gap).max() < 1e-14
    assert result.totals.sum() == pytest.approx(result.active_return, abs=1e-12)
    compounded = float(np.prod(1.0 + result.portfolio_returns.to_numpy())) - 1.0
    assert result.portfolio_return == pytest.approx(compounded, abs=1e-12)


def test_the_same_portfolio_has_nothing_to_explain() -> None:
    result = _run(portfolio_weights=WB)
    assert result.active_return == 0.0
    assert (result.totals == 0.0).all()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"portfolio_weights": WP * 0.9}, "must sum to 1"),
        ({"portfolio_weights": _frame([-0.1, 0.6, 0.3, 0.2])}, "at least zero"),
        ({"classes": {"world": "equity"}}, "classes must name"),
        ({"currencies": {"world": "USD"}}, "currencies must name"),
        ({"portfolio_cost": 1.0}, "cost"),
        ({"benchmark_cost": -0.1}, "cost"),
        ({"local_returns": _frame([-1.0, -1.0, -1.0, -1.0])}, "cannot be linked"),
    ],
)
def test_refusals(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _run(**changes)


def test_the_tables_must_match() -> None:
    later = WB.set_axis(pd.DatetimeIndex(["2025-02-28"]), axis=0)
    with pytest.raises(AlignmentError):
        _run(benchmark_weights=later)
    with pytest.raises(ValidationError, match="same assets"):
        _run(benchmark_weights=WB[ASSETS[::-1]])
