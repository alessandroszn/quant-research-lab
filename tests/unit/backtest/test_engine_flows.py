"""Cash flows in the backtest engine, by hand (design note 14.2b)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.backtest.engine import TradeOnSignal, run_backtest_targets
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.optimization.rebalancing import CalendarPolicy, CostModel
from qrlab.simulation.plan import TaxModel

DATES = pd.date_range("2024-01-31", periods=3, freq="ME")


def _run(
    returns: pd.DataFrame,
    flows: pd.Series | None,
    *,
    weights: dict[str, float],
    initial: str = "1000",
    cost: float = 0.0,
    tax: float = 0.0,
    policy: object = None,
) -> object:
    targets = pd.DataFrame(columns=returns.columns, index=pd.DatetimeIndex([]), dtype=float)
    return run_backtest_targets(
        returns,
        targets,
        execution_lag=1,
        policy=TradeOnSignal() if policy is None else policy,  # type: ignore[arg-type]
        costs=CostModel(cost, 0.0),
        taxes=None if tax == 0.0 else TaxModel(tax, 0.0),
        initial_weights=pd.Series(weights),
        initial_value=Money.of(initial, "EUR"),
        long_only=True,
        flows=flows,
    )


def test_a_contribution_buys_at_the_target_and_pays_its_cost() -> None:
    returns = pd.DataFrame({"a": [0.10, 0.0], "b": [0.0, 0.10]}, index=DATES[:2])
    flows = pd.Series([100.0], index=DATES[1:2])
    result = _run(returns, flows, weights={"a": 0.5, "b": 0.5}, cost=0.01)
    # January: 550 + 500. February starts with 50 more of each, then pays 1 % of 100.
    keep = 1 - 1.0 / 1150
    v2 = (600 * 1.0 + 550 * 1.10) * keep
    assert result.net_values.tolist() == pytest.approx([1000.0, 1050.0, v2], rel=1e-12)  # type: ignore[attr-defined]
    # Time-weighted: the period starts with 1050 + 100; the flow's cost is a drag.
    assert result.net_returns.tolist() == pytest.approx([0.05, v2 / 1150 - 1], rel=1e-12)  # type: ignore[attr-defined]
    assert result.gross_returns.iloc[1] == pytest.approx(1205 / 1150 - 1, rel=1e-12)  # type: ignore[attr-defined]
    (record,) = result.flows  # type: ignore[attr-defined]
    assert (record.requested, record.made, record.cost, record.tax) == pytest.approx(
        (100.0, 100.0, 1.0, 0.0)
    )
    assert result.depleted is None  # type: ignore[attr-defined]


def test_a_withdrawal_sells_pro_rata_and_pays_tax_on_the_gain() -> None:
    returns = pd.DataFrame({"a": [0.5, 0.0]}, index=DATES[:2])
    flows = pd.Series([-300.0], index=DATES[1:2])
    result = _run(returns, flows, weights={"a": 1.0}, tax=0.2)
    # 1500 with a cost basis of 1000: selling a fifth realises a gain of 100, taxed 20.
    assert result.net_values.iloc[-1] == pytest.approx(1500 * 0.8 - 20)  # type: ignore[attr-defined]
    assert result.net_returns.iloc[-1] == pytest.approx(1180 / 1200 - 1)  # type: ignore[attr-defined]
    assert result.gross_values.iloc[-1] == pytest.approx(1200.0)  # type: ignore[attr-defined]
    assert result.final_basis.iloc[0] == pytest.approx(800 * 1180 / 1200)  # type: ignore[attr-defined]
    (record,) = result.flows  # type: ignore[attr-defined]
    assert (record.made, record.tax) == pytest.approx((-300.0, 20.0))


def test_a_withdrawal_larger_than_the_value_depletes_the_portfolio() -> None:
    returns = pd.DataFrame({"a": [0.0, 0.0, 0.10]}, index=DATES)
    flows = pd.Series([-60.0, -60.0, -60.0], index=DATES)
    result = _run(returns, flows, weights={"a": 1.0}, initial="100")
    assert result.depleted == DATES[1].date()  # type: ignore[attr-defined]
    assert result.net_values.tolist() == [100.0, 40.0, 0.0, 0.0]  # type: ignore[attr-defined]
    assert [r.made for r in result.flows] == [-60.0, -40.0]  # type: ignore[attr-defined]
    returns_ = result.net_returns  # type: ignore[attr-defined]
    assert returns_.iloc[0] == pytest.approx(0.0)
    assert returns_.iloc[1:].isna().all()  # nothing to measure once empty
    assert result.weights.iloc[1:].isna().all().all()  # type: ignore[attr-defined]
    # The gross ledger runs out on the same withdrawal here and stays empty.
    assert result.gross_values.tolist() == [100.0, 40.0, 0.0, 0.0]  # type: ignore[attr-defined]


def test_the_gross_ledger_goes_on_after_the_net_ledger_runs_out() -> None:
    """Taxes empty the net ledger first; the gross ledger keeps withdrawing and rebalancing."""
    returns = pd.DataFrame({"a": [1.0, 0.0, 0.0], "b": [0.0, 0.0, 0.10]}, index=DATES)
    flows = pd.Series([0.0, -150.0, -10.0], index=DATES)
    result = _run(
        returns, flows, weights={"a": 0.5, "b": 0.5}, initial="100", tax=0.5,
        policy=CalendarPolicy(1),
    )  # fmt: skip
    # January: 100 + 50 = 150, rebalanced to 75 / 75 (the net ledger pays tax on the sale of a).
    net_january = result.net_values.iloc[1]  # type: ignore[attr-defined]
    assert net_january < 150.0
    assert result.depleted == DATES[1].date()  # type: ignore[attr-defined]
    # Gross: 150 - 150 = 0 in February too, so nothing to rebalance; then March stays at 0.
    assert result.gross_values.iloc[-1] == pytest.approx(0.0)  # type: ignore[attr-defined]
    partial = _run(
        returns, pd.Series([0.0, -120.0, -10.0], index=DATES), weights={"a": 0.5, "b": 0.5},
        initial="100", tax=0.9, policy=CalendarPolicy(1),
    )  # fmt: skip
    assert partial.depleted == DATES[1].date()  # type: ignore[attr-defined]
    # Gross: 150 in January (rebalanced to 75/75), 150 - 120 = 30 in February, rebalanced
    # each month; March: 30 - 10 = 20, then 10 x 1.0 + 10 x 1.1 = 21.
    assert partial.gross_values.tolist()[1:] == pytest.approx([150.0, 30.0, 21.0])  # type: ignore[attr-defined]


def test_flows_must_fall_on_periods() -> None:
    returns = pd.DataFrame({"a": [0.0, 0.0]}, index=DATES[:2])
    with pytest.raises(ValidationError, match="flow dates must be dates of the returns index"):
        _run(returns, pd.Series([1.0], index=DATES[2:]), weights={"a": 1.0})
    with pytest.raises(ValidationError, match="unique"):
        _run(returns, pd.Series([1.0, 2.0], index=DATES[[0, 0]]), weights={"a": 1.0})
    with pytest.raises(ValidationError, match="finite"):
        _run(returns, pd.Series([math.nan], index=DATES[:1]), weights={"a": 1.0})
    with pytest.raises(ValidationError, match="flow dates"):
        _run(returns, pd.Series([1.0], index=[0]), weights={"a": 1.0})


def test_no_flows_and_zero_flows_agree() -> None:
    returns = pd.DataFrame({"a": [0.1, -0.05, 0.02], "b": [0.0, 0.02, 0.01]}, index=DATES)
    plain = _run(returns, None, weights={"a": 0.5, "b": 0.5}, cost=0.01, policy=CalendarPolicy(1))
    zeros = _run(
        returns, pd.Series(0.0, index=DATES), weights={"a": 0.5, "b": 0.5}, cost=0.01,
        policy=CalendarPolicy(1),
    )  # fmt: skip
    assert np.allclose(plain.net_values, zeros.net_values, rtol=1e-14)  # type: ignore[attr-defined]
    assert np.allclose(plain.net_returns, zeros.net_returns, rtol=1e-12)  # type: ignore[attr-defined]
    assert zeros.flows == ()  # type: ignore[attr-defined]


def test_a_withdrawal_under_the_italian_loss_rules() -> None:
    """Asset a doubles and b halves: selling 40 % nets b's loss against a's gain."""
    from qrlab.simulation.losses import LossRules

    returns = pd.DataFrame({"a": [1.0, 0.0], "b": [-0.5, 0.0]}, index=DATES[:2])
    flows = pd.Series([-50.0], index=DATES[1:2])
    targets = pd.DataFrame(columns=returns.columns, index=pd.DatetimeIndex([]), dtype=float)

    def run(losses: LossRules | None) -> object:
        return run_backtest_targets(
            returns, targets, execution_lag=1, policy=TradeOnSignal(),
            costs=CostModel(0.0, 0.0), taxes=TaxModel(0.25, 0.0, losses=losses),
            initial_weights=pd.Series({"a": 0.5, "b": 0.5}), initial_value=Money.of("100", "EUR"),
            long_only=True, flows=flows,
        )  # fmt: skip

    # 125 in all: a 100 (cost 50), b 25 (cost 50). Selling 40 % realises +20 on a, -10 on b.
    assert run(LossRules(4, frozenset())).flows[0].tax == pytest.approx(0.25 * 10)  # type: ignore[attr-defined]
    assert run(None).flows[0].tax == pytest.approx(0.25 * 20)  # type: ignore[attr-defined]


def test_the_gross_ledger_inside_its_band_does_not_trade() -> None:
    from qrlab.optimization.rebalancing import ThresholdPolicy

    returns = pd.DataFrame({"a": [1.0, 0.0, 0.0], "b": [0.0, 0.0, 0.10]}, index=DATES)
    flows = pd.Series([0.0, -120.0, -10.0], index=DATES)
    result = _run(
        returns, flows, weights={"a": 0.5, "b": 0.5}, initial="100", tax=0.9,
        policy=ThresholdPolicy(0.5, "target"),
    )  # fmt: skip
    # No trade in January (a at 2/3 is inside the 50-point band). February: selling 80 % of 150
    # realises 40 of gain, taxed 36, more than the 30 left: the net ledger runs out.
    assert result.depleted == DATES[1].date()  # type: ignore[attr-defined]
    # Gross: 30 left as 20 / 10, never rebalanced; March: 20 / 10 less 10 pro rata, then b +10 %.
    expected = 20 * (20 / 30) + 20 * (10 / 30) * 1.10
    assert result.gross_values.iloc[-1] == pytest.approx(expected)  # type: ignore[attr-defined]
