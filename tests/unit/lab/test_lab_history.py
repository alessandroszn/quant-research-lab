"""The history lab's computations, by hand (design note 14.2a)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.backtest import run_backtest
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.lab import (
    EPISODES,
    check_weights,
    deep_drawdowns,
    episode,
    episode_block_returns,
    episode_table,
    hold,
    label,
    price_index,
    rolling_table,
)
from qrlab.optimization.rebalancing import CalendarPolicy, CostModel, ThresholdPolicy

MONTHS = pd.date_range("2024-01-31", periods=3, freq="ME")
RETURNS = pd.DataFrame({"a": [0.10, -0.05, 0.02], "b": [0.0, 0.02, 0.01]}, index=MONTHS)
HALF = pd.Series({"a": 0.5, "b": 0.5})


def _years(first: int, values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range(f"{first}-12-31", periods=len(values), freq="YE"))


def test_weights_are_long_only_and_add_up_to_one() -> None:
    assert check_weights({"b": 0.4, "a": 0.6}, ["a", "b"]).tolist() == [0.6, 0.4]
    with pytest.raises(ValidationError, match=r"add up to 1, they add up to 0.9"):
        check_weights({"a": 0.5, "b": 0.4}, ["a", "b"])
    with pytest.raises(ValidationError, match="not negative"):
        check_weights({"a": 1.5, "b": -0.5}, ["a", "b"])
    with pytest.raises(ValidationError, match="not negative"):
        check_weights({"a": math.nan, "b": 1.0}, ["a", "b"])
    with pytest.raises(ValidationError, match=r"weights for blocks not chosen: \['c'\]"):
        check_weights({"a": 0.5, "b": 0.3, "c": 0.2}, ["a", "b"])
    with pytest.raises(ValidationError, match=r"no weight for \['b'\]"):
        check_weights({"a": 1.0}, ["a", "b"])
    # Regression (found in 14.6b, R7a): no weights at all raised a TypeError from NumPy, as the
    # empty series had no number type; a new candidate in the Lab has none yet.
    with pytest.raises(ValidationError, match=r"add up to 1, they add up to 0.0"):
        check_weights({}, [])


def test_monthly_rebalancing_with_costs_by_hand() -> None:
    """1000 split 50/50, rebalanced each month; 1 % of the traded value plus 1 per asset."""
    result = hold(
        RETURNS, HALF, policy=CalendarPolicy(1), costs=CostModel(0.01, 1.0), tax=None,
        initial_value=Money.of("1000", "EUR"),
    )  # fmt: skip
    # January: 550 + 500 = 1050; back to 525 each trades 25 + 25 = 50: cost 0.5 + 2 = 2.5.
    v1 = 1050.0 - (0.01 * 50 + 2)
    # February on 1047.5 split evenly: a falls 5 %, b rises 2 %; the trade is twice the gap.
    a2, b2 = v1 / 2 * 0.95, v1 / 2 * 1.02
    v2 = a2 + b2 - (0.01 * abs(a2 - b2) + 2)
    a3, b3 = v2 / 2 * 1.02, v2 / 2 * 1.01
    v3 = a3 + b3 - (0.01 * abs(a3 - b3) + 2)
    assert result.net_values.tolist()[1:] == pytest.approx([v1, v2, v3], rel=1e-12)
    # Gross: rebalanced at no cost.
    g1 = 1050.0
    g2 = g1 / 2 * 0.95 + g1 / 2 * 1.02
    g3 = g2 / 2 * 1.02 + g2 / 2 * 1.01
    assert result.gross_values.tolist()[1:] == pytest.approx([g1, g2, g3], rel=1e-12)
    costs = (0.01 * 50 + 2) + (0.01 * abs(a2 - b2) + 2) + (0.01 * abs(a3 - b3) + 2)
    assert result.costs_paid == pytest.approx(costs, rel=1e-12)
    assert len(result.executions) == 3


def test_buy_and_hold_never_trades_and_matches_the_strategy_entry_point() -> None:
    result = hold(
        RETURNS, HALF, policy=None, costs=CostModel(0.01, 1.0), tax=None,
        initial_value=Money.of("1000", "EUR"),
    )  # fmt: skip
    assert result.executions == ()
    a = 500 * 1.10 * 0.95 * 1.02
    b = 500 * 1.00 * 1.02 * 1.01
    assert result.net_values.iloc[-1] == pytest.approx(a + b, rel=1e-12)
    band = hold(
        RETURNS, HALF, policy=ThresholdPolicy(0.02, "target"), costs=CostModel(0.0, 0.0),
        tax=None, initial_value=Money.of("1000", "EUR"),
    )  # fmt: skip
    same = run_backtest(
        RETURNS, lambda history: None, decide_every=1, execution_lag=1,
        policy=ThresholdPolicy(0.02, "target"), costs=CostModel(0.0, 0.0), taxes=None,
        initial_weights=HALF, initial_value=Money.of("1000", "EUR"), long_only=True,
    )  # fmt: skip
    pd.testing.assert_series_equal(band.net_values, same.net_values)


def test_the_price_index() -> None:
    inflation = pd.Series([0.01, 0.02, 0.03], index=MONTHS)
    assert price_index(inflation, MONTHS[:2]).tolist() == pytest.approx([1.01, 1.01 * 1.02])
    with pytest.raises(ValidationError, match="no inflation for 2024-03-31"):
        price_index(inflation.iloc[:2], MONTHS)


def test_rolling_windows_by_hand() -> None:
    returns = _years(2001, [0.10, -0.20, 0.05, 0.10])
    table = rolling_table(returns, horizons=[1, 2, 5], frequency=Frequency.ANNUAL)
    one = table.loc[1]
    assert one["windows"] == 4
    assert one["worst"] == pytest.approx(-0.20)
    # The 5th percentile between the two lowest of -0.20, 0.05, 0.10, 0.10: 0.15 of the way.
    assert one["p5"] == pytest.approx(-0.20 + 0.15 * 0.25)
    assert one["median"] == pytest.approx(0.075)
    assert one["best"] == pytest.approx(0.10)
    assert one["share_below_zero"] == pytest.approx(0.25)
    assert (one["worst_from"], one["worst_to"]) == ("2002", "2002")
    two = table.loc[2]
    assert two["windows"] == 3
    assert two["worst"] == pytest.approx(math.sqrt(0.80 * 1.05) - 1)  # 2002 and 2003
    assert (two["worst_from"], two["worst_to"]) == ("2002", "2003")
    assert two["share_below_zero"] == pytest.approx(2 / 3)
    assert table.loc[5, "windows"] == 0
    assert "not enough data: 4 periods, 5 needed" in str(table.loc[5, "note"])
    monthly = rolling_table(
        pd.Series([0.01] * 24, index=pd.date_range("2020-01-31", periods=24, freq="ME")),
        horizons=[1], frequency=Frequency.MONTHLY,
    )  # fmt: skip
    assert monthly.loc[1, "windows"] == 13
    assert monthly.loc[1, "worst"] == pytest.approx(1.01**12 - 1)


def test_an_episode_by_hand() -> None:
    """1929 to 1932: -10 %, -20 %, +10 %, +5 %; then +30 % in 1933 brings it back."""
    nominal = _years(1928, [0.02, -0.10, -0.20, 0.10, 0.05, 0.30, 0.0])
    real = nominal - 0.01
    table = episode_table(
        nominal, real, [episode("crash_1929"), episode("oil_1973")], Frequency.ANNUAL
    )
    crash = table.loc["crash_1929"]
    assert crash["covered"]
    assert (crash["window_first"], crash["window_last"]) == ("1929", "1932")
    assert crash["nominal_return"] == pytest.approx(0.9 * 0.8 * 1.1 * 1.05 - 1)
    real_wealth = np.cumprod([0.89, 0.79, 1.09, 1.04, 1.29])
    assert crash["real_return"] == pytest.approx(real_wealth[3] - 1)
    assert crash["worst_drawdown"] == pytest.approx(0.89 * 0.79 - 1)  # the real trough, 1930
    assert crash["recovered"] == "1933"  # 0.89 x 0.79 x 1.09 x 1.04 x 1.29 > 1
    assert crash["periods_to_recover"] == 5
    oil = table.loc["oil_1973"]
    assert not oil["covered"]
    assert "the data run from 1928 to 1934" in oil["note"]
    gains = episode_table(_years(1928, [0.1] * 6), None, [episode("crash_1929")], Frequency.ANNUAL)
    assert gains.loc["crash_1929", "recovered"] == "never below its start"
    assert gains.loc["crash_1929", "periods_to_recover"] == 0
    assert gains["real_return"].isna().tolist() == [True]
    lost = episode_table(_years(1928, [0.0, -0.5, 0.1, 0.1, 0.1]), None,
                         [episode("crash_1929")], Frequency.ANNUAL)  # fmt: skip
    assert lost.loc["crash_1929", "recovered"] == "not by 1932"
    assert lost["periods_to_recover"].isna().tolist() == [True]


def test_block_returns_over_episodes() -> None:
    returns = pd.DataFrame(
        {"x": [0.1, -0.2, 0.1, 0.1], "y": [0.0, 0.01, 0.01, 0.01]},
        index=pd.date_range("2020-01-31", periods=4, freq="ME"),
    )
    table = episode_block_returns(
        returns, [episode("covid_2020"), episode("gfc_2007")], Frequency.MONTHLY
    )
    assert table.loc["covid_2020", "x"] == pytest.approx(0.8 * 1.1 - 1)  # February and March
    assert table.loc["covid_2020", "y"] == pytest.approx(1.01**2 - 1)
    assert table.loc["gfc_2007"].isna().all()


def test_deep_drawdowns() -> None:
    returns = _years(2001, [0.10, -0.30, 0.50, -0.05, -0.08])
    table = deep_drawdowns(returns, Frequency.ANNUAL)
    assert list(table.index) == [1, 2]
    first = table.loc[1]
    assert (first["peak"], first["trough"], first["recovery"]) == ("2001", "2002", "2003")
    assert first["depth"] == pytest.approx(-0.30)
    assert first["periods_to_recovery"] == 2
    second = table.loc[2]
    assert second["recovery"] == "not recovered"
    assert second["depth"] == pytest.approx(0.95 * 0.92 - 1)
    assert table["periods_to_recovery"].isna().tolist() == [False, True]
    from_start = deep_drawdowns(_years(2001, [-0.2, 0.3]), Frequency.ANNUAL)
    assert from_start.loc[1, "peak"] == "start of the data"
    assert deep_drawdowns(_years(2001, [-0.05, 0.1]), Frequency.ANNUAL).empty


def test_the_episode_library() -> None:
    assert len(EPISODES) == 12
    assert list(EPISODES)[:2] == ["crash_1929", "oil_1973"]
    for item in EPISODES.values():
        assert item.description.strip()
        assert item.dating.strip()
        monthly = item.window(Frequency.MONTHLY)
        annual = item.window(Frequency.ANNUAL)
        assert monthly[0] <= monthly[1]
        assert monthly[0].day == monthly[0].days_in_month
        assert (annual[0].year, annual[1].year) == (monthly[0].year, monthly[1].year)
        assert (annual[0].month, annual[1].month) == (12, 12)
    japan = episode("japan_1990")
    assert label(japan.window(Frequency.MONTHLY)[0], Frequency.MONTHLY) == "1990-01"
    with pytest.raises(ValidationError, match="unknown episode 'brexit'"):
        episode("brexit")
    with pytest.raises(ValidationError, match="monthly or annual"):
        japan.window(Frequency.DAILY)
