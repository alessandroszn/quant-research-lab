"""The margin account of the backtest engine on the hand examples of design note 22.7.

Value 100, monthly; the cash block returns 0.25 % a month unless a test says otherwise.

1. 130/30, fee 3 %: net 102.225, gross 102.3, fee 0.075.
2. Leverage 1.5, debit spread 1 %: net 102.8333, gross 102.875.
3. A short with its proceeds in cash, credit spread 0.5 %, fee 3 %: net 103.1667, gross 103.5.
4. Three times levered, A -20 %, maintenance 25 %, cost 0.1 %: called, 39.0933 left.
5. The same with A -35 %: wiped out, 5.8617 owed.
6. Taxes on a short: half covered after a 10 % fall realises +5; covered after a 20 % rise, -20.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from qrlab.backtest import BacktestResult, Financing, TradeOnSignal, run_backtest_targets
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.optimization import CalendarPolicy, CostModel, ThresholdPolicy, TradeLimits
from qrlab.simulation import TaxModel

MONTHS = pd.date_range("2020-01-31", periods=2, freq="ME")
FREE = CostModel(0.0, 0.0)
VALUE = Money.of("100", "EUR")
NO_TARGETS = pd.DataFrame(columns=["A", "B"], index=pd.DatetimeIndex([]), dtype=float)


def _financing(index: pd.Index = MONTHS, **changes: object) -> Financing:
    kwargs: dict[str, object] = {
        "cash_returns": pd.Series(0.0025, index=index),
        "credit_spread": 0.0,
        "debit_spread": 0.0,
        "borrow_fees": pd.Series({"A": 0.0, "B": 0.0}),
        "initial_margin": 0.25,
        "maintenance_margin": 0.25,
        "periods_per_year": 12,
    }
    kwargs.update(changes)
    return Financing(**kwargs)  # type: ignore[arg-type]


def _returns(*rows: tuple[float, float]) -> pd.DataFrame:
    index = pd.date_range("2020-01-31", periods=len(rows), freq="ME")
    return pd.DataFrame(list(rows), index=index, columns=["A", "B"])


def _hold(
    returns: pd.DataFrame,
    weights: dict[str, float],
    financing: Financing,
    **changes: object,
) -> BacktestResult:
    kwargs: dict[str, object] = {
        "execution_lag": 1,
        "policy": TradeOnSignal(),
        "costs": FREE,
        "taxes": None,
        "initial_weights": pd.Series(weights),
        "initial_value": VALUE,
        "long_only": False,
        "financing": financing,
    }
    targets = changes.pop("targets", NO_TARGETS)
    kwargs.update(changes)
    return run_backtest_targets(returns, targets, **kwargs)  # type: ignore[arg-type]


def test_130_30_with_a_borrowing_fee() -> None:
    fees = pd.Series({"A": 0.0, "B": 0.03})
    result = _hold(_returns((0.02, 0.01)), {"A": 1.3, "B": -0.3}, _financing(borrow_fees=fees))
    assert result.net_values.iloc[-1] == pytest.approx(102.225, abs=1e-9)
    assert result.gross_values.iloc[-1] == pytest.approx(102.3, abs=1e-9)
    record = result.financing
    assert record is not None
    assert record.borrow_fees_paid == pytest.approx(0.075, abs=1e-12)
    assert record.exposure.iloc[-1] == pytest.approx((132.6 + 30.3) / 102.225)
    assert record.cash.iloc[-1] == pytest.approx(-0.075 / 102.225)


def test_leverage_pays_the_debit_spread() -> None:
    result = _hold(_returns((0.02, 0.0)), {"A": 1.5, "B": 0.0}, _financing(debit_spread=0.01))
    assert result.net_values.iloc[-1] == pytest.approx(102.833333333, abs=1e-8)
    assert result.gross_values.iloc[-1] == pytest.approx(102.875, abs=1e-9)
    assert result.financing is not None
    assert result.financing.interest_paid == pytest.approx(50 * (0.0025 + 0.01 / 12))
    assert result.financing.interest_earned == 0.0


def test_a_short_with_its_proceeds_in_cash() -> None:
    fees = pd.Series({"A": 0.0, "B": 0.03})
    financing = _financing(credit_spread=0.005, borrow_fees=fees)
    result = _hold(_returns((0.0, -0.03)), {"A": 0.0, "B": -1.0}, financing)
    assert result.net_values.iloc[-1] == pytest.approx(103.166666667, abs=1e-8)
    assert result.gross_values.iloc[-1] == pytest.approx(103.5, abs=1e-9)
    assert result.financing is not None
    assert result.financing.interest_earned == pytest.approx(200 * (0.0025 - 0.005 / 12))
    assert result.financing.borrow_fees_paid == pytest.approx(0.25)


def test_a_margin_call_closes_everything_and_keeps_the_rest_in_cash() -> None:
    returns = _returns((-0.20, 0.0), (0.10, 0.0))
    result = _hold(
        returns, {"A": 3.0, "B": 0.0}, _financing(debit_spread=0.01),
        costs=CostModel(0.001, 0.0),
    )  # fmt: skip
    record = result.financing
    assert record is not None
    assert record.margin_call == date(2020, 1, 31)
    assert not record.wiped_out
    assert record.owed == 0.0
    assert result.net_values.iloc[1] == pytest.approx(39.093333333, abs=1e-8)
    assert result.net_returns.iloc[0] == pytest.approx(-0.609066667, abs=1e-8)
    assert result.costs_paid == pytest.approx(0.24)
    assert result.executions[-1].margin_call
    # the cash earns the cash block afterwards, and the block's +10 % is not earned
    assert result.net_values.iloc[2] == pytest.approx(39.093333333 * 1.0025, abs=1e-8)
    # the gross ledger, with no spread and no cost, is called the same month: 39.5 left
    assert record.gross_margin_call == date(2020, 1, 31)
    assert result.gross_values.iloc[2] == pytest.approx(39.5 * 1.0025)
    assert result.weights.iloc[-1].tolist() == [0.0, 0.0]
    assert record.exposure.iloc[-1] == 0.0


def test_a_wipe_out_records_what_is_owed() -> None:
    returns = _returns((-0.35, 0.0), (0.10, 0.0))
    result = _hold(
        returns, {"A": 3.0, "B": 0.0}, _financing(debit_spread=0.01),
        costs=CostModel(0.001, 0.0),
    )  # fmt: skip
    record = result.financing
    assert record is not None
    assert record.wiped_out
    assert record.margin_call == date(2020, 1, 31)
    assert record.owed == pytest.approx(5.861666667, abs=1e-8)
    assert result.net_values.iloc[1:].tolist() == [0.0, 0.0]
    assert result.net_returns.iloc[0] == -1.0
    assert np.isnan(result.net_returns.iloc[1])
    assert result.weights.iloc[-1].isna().all()


def test_the_margin_holds_when_the_equity_covers_it() -> None:
    # A at 3, cash -2: A -10 % leaves 70 against 0.25 x 270 = 67.5, so no call
    result = _hold(
        _returns((-0.10, 0.0)),
        {"A": 3.0, "B": 0.0},
        _financing(cash_returns=pd.Series(0.0, index=MONTHS[:1])),
    )
    assert result.financing is not None
    assert result.financing.margin_call is None
    assert result.net_values.iloc[-1] == pytest.approx(70.0)


def _short_then_cover(first: float, kept: float) -> BacktestResult:
    returns = _returns((0.0, first), (0.0, 0.0))
    value = 200.0 - 100.0 * (1.0 + first)
    target = pd.DataFrame(
        [[0.0, kept / value]], index=pd.DatetimeIndex([returns.index[0]]), columns=["A", "B"]
    )  # decided at the close of month 1, traded at the close of month 2
    financing = _financing(cash_returns=pd.Series(0.0, index=returns.index))
    return _hold(
        returns, {"A": 0.0, "B": -1.0}, financing, targets=target, taxes=TaxModel(0.26, 0.0)
    )


def test_covering_half_a_short_after_a_fall_realises_a_gain() -> None:
    result = _short_then_cover(-0.10, -45.0)
    assert result.taxes_paid == pytest.approx(0.26 * 5.0)
    assert result.net_values.iloc[-1] == pytest.approx(110.0 - 1.3)
    keep = 1.0 - 1.3 / 110.0
    assert result.final_basis["B"] == pytest.approx(-50.0 * keep)


def test_covering_a_short_after_a_rise_realises_a_loss() -> None:
    result = _short_then_cover(0.20, 0.0)
    assert result.taxes_paid == 0.0
    assert result.net_values.iloc[-1] == pytest.approx(80.0)
    assert result.final_basis["B"] == 0.0


def test_a_long_that_turns_short_closes_then_opens() -> None:
    returns = _returns((0.10, 0.0), (0.0, 0.0))
    target = pd.DataFrame(
        [[-0.5, 0.0]], index=pd.DatetimeIndex([returns.index[0]]), columns=["A", "B"]
    )
    financing = _financing(cash_returns=pd.Series(0.0, index=returns.index))
    result = _hold(
        returns, {"A": 1.0, "B": 0.0}, financing, targets=target, taxes=TaxModel(0.26, 0.0)
    )
    assert result.taxes_paid == pytest.approx(2.6)
    keep = 1.0 - 2.6 / 110.0
    assert result.final_basis["A"] == pytest.approx(-55.0 * keep)
    assert result.weights.iloc[-1]["A"] == pytest.approx(-0.5)


def test_a_threshold_trades_back_to_the_levered_target() -> None:
    returns = _returns((0.10, 0.0))
    financing = _financing(cash_returns=pd.Series(0.0, index=returns.index))
    result = _hold(returns, {"A": 1.5, "B": 0.0}, financing, policy=ThresholdPolicy(0.05, "target"))
    assert result.net_values.iloc[-1] == pytest.approx(115.0)
    assert result.weights.iloc[-1]["A"] == pytest.approx(1.5)
    assert result.financing is not None
    assert result.financing.cash.iloc[-1] == pytest.approx(-0.5)


def test_band_edge_leaves_the_rest_to_the_cash() -> None:
    returns = _returns((0.10, 0.0))
    financing = _financing(cash_returns=pd.Series(0.0, index=returns.index))
    result = _hold(returns, {"A": 1.5, "B": 0.0}, financing, policy=ThresholdPolicy(0.05, "band"))
    # A drifted to 165 / 115 = 1.4348, below 1.5 by more than 0.05: it goes to 1.45
    assert result.weights.iloc[-1]["A"] == pytest.approx(1.45)
    assert result.weights.iloc[-1]["B"] == 0.0


TOY = pd.DataFrame(
    [[0.10, 0.0], [-0.05, 0.05], [0.0, 0.0], [0.05, -0.05]],
    index=pd.date_range("2020-01-31", periods=4, freq="ME"),
    columns=["A", "B"],
)


@pytest.mark.parametrize(
    "policy", [TradeOnSignal(), CalendarPolicy(1), ThresholdPolicy(0.02, "target")]
)
def test_no_short_and_no_cash_gives_todays_numbers(policy: object) -> None:
    weights = pd.Series({"A": 0.6, "B": 0.4})
    kwargs: dict[str, object] = {
        "execution_lag": 1, "policy": policy, "costs": CostModel(0.001, 0.5),
        "taxes": TaxModel(0.26, 0.0), "initial_weights": weights, "initial_value": VALUE,
        "long_only": True, "ongoing_fees": pd.Series({"A": 0.001, "B": 0.0}),
    }  # fmt: skip
    today = run_backtest_targets(TOY, NO_TARGETS, **kwargs)  # type: ignore[arg-type]
    financing = _financing(
        TOY.index, cash_returns=pd.Series(0.003, index=TOY.index), credit_spread=0.01,
        debit_spread=0.02, borrow_fees=pd.Series({"A": 0.05, "B": 0.05}), initial_margin=0.5,
    )  # fmt: skip
    financed = run_backtest_targets(TOY, NO_TARGETS, financing=financing, **kwargs)  # type: ignore[arg-type]
    np.testing.assert_allclose(financed.net_values, today.net_values, rtol=1e-12)
    np.testing.assert_allclose(financed.gross_values, today.gross_values, rtol=1e-12)
    assert financed.costs_paid == pytest.approx(today.costs_paid, rel=1e-12)
    assert financed.taxes_paid == pytest.approx(today.taxes_paid, rel=1e-12)
    assert financed.fees_paid == pytest.approx(today.fees_paid, rel=1e-12)


@pytest.mark.parametrize(("block", "cash"), [(0.04, 0.001), (-0.07, 0.003), (0.0, -0.001)])
def test_a_short_earns_twice_the_cash_less_the_block(block: float, cash: float) -> None:
    financing = _financing(cash_returns=pd.Series(cash, index=MONTHS[:1]))
    result = _hold(_returns((0.0, block)), {"A": 0.0, "B": -1.0}, financing)
    assert result.net_returns.iloc[0] == pytest.approx(2 * cash - block, abs=1e-15)


def test_ongoing_fees_are_charged_on_longs_only() -> None:
    financing = _financing(cash_returns=pd.Series(0.0, index=MONTHS[:1]))
    fees = pd.Series({"A": 0.01, "B": 0.01})
    result = _hold(_returns((0.0, 0.0)), {"A": 1.3, "B": -0.3}, financing, ongoing_fees=fees)
    assert result.fees_paid == pytest.approx(0.013 * 100)
    assert result.net_values.iloc[-1] == pytest.approx(100 - 1.3)


def test_a_target_beyond_the_initial_margin_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"gross exposure 5 .* at most 4"):
        _hold(_returns((0.0, 0.0)), {"A": 3.0, "B": -2.0}, _financing())


def test_a_later_target_beyond_the_initial_margin_is_refused() -> None:
    returns = _returns((0.0, 0.0), (0.0, 0.0))
    target = pd.DataFrame([[4.5, 0.0]], index=pd.DatetimeIndex([returns.index[0]]),
                          columns=["A", "B"])  # fmt: skip
    with pytest.raises(ValidationError, match="target 2020-01-31: gross exposure"):
        _hold(returns, {"A": 1.0, "B": 0.0}, _financing(returns.index), targets=target)


def test_a_missing_cash_return_is_refused() -> None:
    returns = _returns((0.0, 0.0), (0.0, 0.0))
    with pytest.raises(ValidationError, match="no cash return for 2020-02-29"):
        _hold(returns, {"A": 1.0, "B": 0.0}, _financing(MONTHS[:1]))


def test_flows_and_trade_limits_are_refused_with_financing() -> None:
    returns = _returns((0.0, 0.0))
    with pytest.raises(ValidationError, match="cash flows"):
        _hold(returns, {"A": 1.0, "B": 0.0}, _financing(),
              flows=pd.Series({returns.index[0]: 10.0}))  # fmt: skip
    with pytest.raises(ValidationError, match="trade limits"):
        _hold(returns, {"A": 1.0, "B": 0.0}, _financing(), trade_limits=TradeLimits(None, 0.01))


def test_long_only_still_refuses_a_short() -> None:
    with pytest.raises(ValidationError, match="negative weights with long_only"):
        _hold(_returns((0.0, 0.0)), {"A": 1.3, "B": -0.3}, _financing(), long_only=True)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"maintenance_margin": 0.5, "initial_margin": 0.25}, "maintenance_margin"),
        ({"initial_margin": 0.0}, "initial_margin"),
        ({"initial_margin": 1.5}, "initial_margin"),
        ({"credit_spread": -0.01}, "credit_spread"),
        ({"debit_spread": float("nan")}, "debit_spread"),
        ({"borrow_fees": pd.Series({"A": -0.01, "B": 0.0})}, "borrow fees"),
        ({"periods_per_year": 0}, "periods_per_year"),
    ],
)
def test_bad_financing_is_refused(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _financing(MONTHS, **changes)


def test_borrow_fees_must_cover_the_assets() -> None:
    with pytest.raises(ValidationError, match="borrow fees must cover exactly"):
        _hold(_returns((0.0, 0.0)), {"A": 1.0, "B": 0.0},
              _financing(borrow_fees=pd.Series({"A": 0.0})))  # fmt: skip


def test_without_financing_nothing_is_recorded() -> None:
    result = run_backtest_targets(
        TOY, NO_TARGETS, execution_lag=1, policy=TradeOnSignal(), costs=FREE, taxes=None,
        initial_weights=pd.Series({"A": 0.5, "B": 0.5}), initial_value=VALUE, long_only=True,
    )  # fmt: skip
    assert result.financing is None
    assert not any(e.margin_call for e in result.executions)
