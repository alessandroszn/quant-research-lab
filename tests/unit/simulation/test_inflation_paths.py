"""Inflation that varies by path in projections, by hand (design note 14.3a)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.simulation import Flow, Plan, SimulatedReturns, TaxModel, project


def _plan(flows: tuple[Flow, ...], initial: float = 100.0) -> Plan:
    return Plan(
        initial_wealth=initial,
        currency=Currency("EUR"),
        weights=pd.Series({"a": 1.0}),
        periods_per_year=1,
        flows=flows,
        flow_timing="start",
        rebalance_every=None,
        annual_cost=0.0,
        inflation=0.02,  # ignored when inflation_paths are given
        taxes=TaxModel(0.0, 0.0),
    )


FLAT = SimulatedReturns(np.zeros((2, 2, 1)), ("a",), "test")


def test_each_path_deflates_with_its_own_index_and_grows_its_flows() -> None:
    plan = _plan((Flow("contribution", 10.0, 0, 1, True),))
    inflation = np.array([[0.1, 0.1], [0.0, 0.5]])
    projection = project(plan, FLAT, inflation_paths=inflation)
    # Path 0: +10 at a level of 1, then +11 at 1.1; prices 1, 1.1, 1.21.
    # Path 1: +10 at 1, then +10 at 1.0; prices 1, 1.0, 1.5.
    assert np.allclose(projection.nominal, [[100, 110, 121], [100, 110, 120]], rtol=1e-12)
    assert np.allclose(projection.real, [[100, 100, 100], [100, 110, 80]], rtol=1e-12)


def test_a_withdrawal_that_inflation_makes_too_large() -> None:
    plan = _plan((Flow("withdrawal", 60.0, 0, 1, True),), initial=150.0)
    inflation = np.array([[0.0, 0.0], [0.6, 0.0]])
    projection = project(plan, FLAT, inflation_paths=inflation)
    # Both: 150 - 60 = 90. Then path 0 takes 60 more; path 1 needs 96 and has 90.
    assert projection.depleted_period.tolist() == [-1, 1]
    assert projection.nominal[:, -1].tolist() == pytest.approx([30.0, 0.0])
    assert projection.shortfall.tolist() == pytest.approx([0.0, 6.0])


def test_without_paths_the_constant_rate_applies() -> None:
    plan = _plan((Flow("contribution", 10.0, 0, 1, True),))
    projection = project(plan, FLAT)
    assert projection.nominal[0].tolist() == pytest.approx([100, 110, 120.2])
    assert projection.real[0, -1] == pytest.approx(120.2 / 1.02**2)


@pytest.mark.parametrize(
    ("inflation", "message"),
    [
        (np.zeros((2, 3)), "shape"),
        (np.array([[0.0, np.nan], [0.0, 0.0]]), "finite"),
        (np.array([[0.0, -1.0], [0.0, 0.0]]), "above -100"),
    ],
)
def test_inflation_paths_are_checked(inflation: np.ndarray, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        project(_plan(()), FLAT, inflation_paths=inflation)
