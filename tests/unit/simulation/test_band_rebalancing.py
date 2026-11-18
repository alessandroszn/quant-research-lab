"""Rebalancing on a band in projections, by hand (design note 14.3b)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.simulation import Flow, Plan, SimulatedReturns, TaxModel, project


def _plan(weights: dict[str, float], **changes: object) -> Plan:
    fields: dict[str, object] = {
        "initial_wealth": 100.0,
        "currency": Currency("EUR"),
        "weights": pd.Series(weights),
        "periods_per_year": 1,
        "flows": (),
        "flow_timing": "start",
        "rebalance_every": None,
        "annual_cost": 0.0,
        "inflation": 0.0,
        "taxes": TaxModel(0.0, 0.0),
        **changes,
    }
    return Plan(**fields)  # type: ignore[arg-type]


def test_back_to_the_target_only_when_outside_the_band() -> None:
    plan = _plan({"a": 0.5, "b": 0.5}, rebalance_band=0.05)
    # Path 0: a +50 % puts it at 0.6, outside the band; path 1: a +10 % puts it at 0.524.
    returns = np.array([[[0.5, 0.0], [0.0, 0.10]], [[0.1, 0.0], [0.0, 0.10]]])
    projection = project(plan, SimulatedReturns(returns, ("a", "b"), "test"))
    # Path 0 is rebalanced to 62.5 / 62.5 after the first period, so b's 10 % adds 6.25.
    assert projection.nominal[0].tolist() == pytest.approx([100.0, 125.0, 131.25])
    # Path 1 stays at 55 / 50, so b's 10 % adds 5.
    assert projection.nominal[1].tolist() == pytest.approx([100.0, 105.0, 110.0])


def test_to_the_edge_of_the_band_by_hand() -> None:
    """Targets 40 / 40 / 20; a doubles: weights 4/7, 2/7, 1/7. Band 10 points."""
    plan = _plan({"a": 0.4, "b": 0.4, "c": 0.2}, rebalance_band=0.10, band_to="band")
    returns = np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    projection = project(plan, SimulatedReturns(returns, ("a", "b", "c"), "test"))
    # a and b are clipped to 0.5 and 0.3; c, inside the band, takes the residual: 1 - 0.8 - 1/7
    # on top of its 1/7, i.e. 0.2. On 140, c holds 28; in the second period c doubles.
    assert projection.nominal[0].tolist() == pytest.approx([100.0, 140.0, 140.0 + 28.0])


def test_bands_pay_tax_and_skip_empty_paths() -> None:
    plan = _plan(
        {"a": 0.5, "b": 0.5},
        rebalance_band=0.05,
        taxes=TaxModel(0.5, 0.0),
        flows=(Flow("withdrawal", 200.0, 1, 1, False),),
    )
    returns = np.array([[[1.0, 0.0], [0.0, 0.0]]])
    no_flows = project(replace(plan, flows=()), SimulatedReturns(returns, ("a", "b"), "test"))
    # 100 + 50 = 150: back to 75 / 75 sells 25 of a's 100 (cost 50), a gain of 12.5, taxed half.
    assert no_flows.taxes_paid[0] == pytest.approx(6.25)
    assert no_flows.nominal[0, 1] == pytest.approx(150.0 - 6.25)
    # With a withdrawal larger than the value, the path empties and is never rebalanced again.
    projection = project(plan, SimulatedReturns(returns, ("a", "b"), "test"))
    assert projection.depleted_period.tolist() == [1]
    assert projection.nominal[0, -1] == 0.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rebalance_band": 0.0}, "rebalance_band"),
        ({"rebalance_band": 1.0}, "rebalance_band"),
        ({"band_to": "edge"}, "band_to"),
    ],
)
def test_bands_are_checked(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _plan({"a": 1.0}, **changes)
