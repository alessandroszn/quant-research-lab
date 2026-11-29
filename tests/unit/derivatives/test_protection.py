"""Protected sleeves: puts and collars rolled on a block (design note 17.7, step 17.7b).

The expected values are the note's hand examples, computed by an independent script (plain
NumPy and SciPy), not with qrlab:

- example 6, one put and one roll: the forward, the puts at three strikes with the skew, the
  zero-cost collar's call and one quarter's outcome;
- example 7, the sleeve marked monthly with a spread, along 100, 92, 88, 95;
- example 8, the zero-cost collar on that put with the spread;
- example 9, parity: a collar struck at the forward is cash, whatever the volatility;
- example 10, the rules' inputs: the trailing realised volatility and the cash rate.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    OptionType,
    Strategy,
    bsm_value,
    bsm_values,
    cash_rate,
    protected_returns,
    skewed_volatility,
    trailing_volatility,
    zero_cost_strike,
)
from qrlab.derivatives.protection import VOLATILITY_FLOOR

CALL, PUT = OptionType.CALL, OptionType.PUT
PPY = 12


def _flat(value: float, n: int) -> np.ndarray:
    return np.full(n + 1, value)


def _returns(*levels: float) -> np.ndarray:
    values = np.array(levels, dtype=np.float64)
    return np.asarray(values[1:] / values[:-1] - 1.0)


def test_the_vectorised_values_match_bsm_value() -> None:
    rng = np.random.default_rng(17)
    spot = rng.uniform(50, 150, 40)
    strike = rng.uniform(60, 140, 40)
    time = rng.uniform(0.02, 2.0, 40)
    rate = rng.uniform(-0.01, 0.06, 40)
    vol = rng.uniform(0.05, 0.6, 40)
    for kind in (CALL, PUT):
        got = bsm_values(kind, spot=spot, strike=strike, time=time, rate=rate, volatility=vol)
        for i in range(40):
            expected = bsm_value(
                kind, spot=float(spot[i]), strike=float(strike[i]), time=float(time[i]),
                rate=float(rate[i]), dividend_yield=0.0, volatility=float(vol[i]),
            ).price  # fmt: skip
            assert got[i] == pytest.approx(expected, abs=1e-12)


def test_example_6_the_forward_and_the_skewed_puts() -> None:
    forward = 100.0 * math.exp(0.03 * 0.25)
    assert forward == pytest.approx(100.752820, abs=5e-7)
    for share, vol, premium in ((1.00, 0.161125, 2.841362), (0.95, 0.168819, 1.177416),
                                (0.90, 0.176929, 0.400428)):  # fmt: skip
        sigma = skewed_volatility(0.16, strike=100.0 * share, forward=forward, skew=0.15)
        assert sigma == pytest.approx(vol, abs=5e-7)
        value = bsm_values(PUT, spot=100.0, strike=100.0 * share, time=0.25, rate=0.03,
                           volatility=sigma)  # fmt: skip
        assert value == pytest.approx(premium, abs=5e-7)


def test_the_skew_never_goes_below_the_floor() -> None:
    sigma = skewed_volatility(0.16, strike=np.array([100.0, 1e6]), forward=100.0, skew=0.15)
    assert sigma[0] == pytest.approx(0.16)
    assert sigma[1] == VOLATILITY_FLOOR


def test_example_6_the_zero_cost_call() -> None:
    put = 0.400428
    strike = zero_cost_strike(spot=100.0, premium=0.4004278743541878, time=0.25, rate=0.03,
                              atm=0.16, skew=0.15, spread=0.0, put_strike=90.0)  # fmt: skip
    assert strike == pytest.approx(110.281002, abs=5e-7)
    assert put > 0


@pytest.mark.parametrize(
    ("final", "bare", "put", "collar"),
    [(80.0, -0.20, -0.103589, -0.10), (100.0, 0.0, -0.003988, 0.0),
     (120.0, 0.20, 0.195214, 0.102810)],
)  # fmt: skip
def test_example_6_one_quarters_outcome(
    final: float, bare: float, put: float, collar: float
) -> None:
    returns = _returns(100.0, 100.0, 100.0, final)
    common: dict[str, Any] = {
        "rates": _flat(0.03, 3),
        "volatility": _flat(0.16, 3),
        "periods_per_year": PPY,
    }
    protected = protected_returns(
        returns, strategy=Strategy("put", 0.90, None, 3, 0.15, 0.0), **common
    )
    collared = protected_returns(
        returns, strategy=Strategy("collar", 0.90, "zero_cost", 3, 0.15, 0.0), **common
    )
    assert float(np.prod(1 + returns) - 1) == pytest.approx(bare, abs=1e-12)
    assert protected.values[-1] - 1 == pytest.approx(put, abs=5e-7)
    assert collared.values[-1] - 1 == pytest.approx(collar, abs=5e-7)
    assert collared.call_strike[0] == pytest.approx(1.10281002, abs=5e-9)


def test_example_7_the_sleeve_marked_monthly() -> None:
    sleeve = protected_returns(
        _returns(100.0, 92.0, 88.0, 95.0), rates=_flat(0.03, 3), volatility=_flat(0.16, 3),
        strategy=Strategy("put", 0.90, None, 3, 0.15, 0.01), periods_per_year=PPY,
    )  # fmt: skip
    assert sleeve.put_volatility[0] == pytest.approx(0.176929, abs=5e-7)
    assert sleeve.put_mid[0] * 100 == pytest.approx(0.400428, abs=5e-7)
    assert sleeve.put_ask[0] * 100 == pytest.approx(0.443108, abs=5e-7)
    assert 1 / (1 + sleeve.put_ask[0]) == pytest.approx(0.99558847, abs=5e-9)
    assert sleeve.spread_paid[0] * 100 == pytest.approx(0.042492, abs=5e-7)
    assert sleeve.values * 100 == pytest.approx([100.0, 92.982477, 90.248345, 94.580904], abs=5e-6)
    assert sleeve.returns == pytest.approx([-0.070175, -0.029405, 0.048007], abs=5e-7)
    assert sleeve.values[2] - 1 == pytest.approx(-0.0975, abs=5e-5)
    assert sleeve.values[3] - 1 == pytest.approx(-0.0542, abs=5e-5)
    assert sleeve.put_payoff[0] == 0.0
    assert math.isnan(sleeve.call_strike[0])


def test_example_8_the_zero_cost_collar_with_the_spread() -> None:
    sleeve = protected_returns(
        _returns(100.0, 92.0, 88.0, 95.0), rates=_flat(0.03, 3), volatility=_flat(0.16, 3),
        strategy=Strategy("collar", 0.90, "zero_cost", 3, 0.15, 0.01), periods_per_year=PPY,
    )  # fmt: skip
    assert sleeve.call_strike[0] * 100 == pytest.approx(109.509500, abs=5e-6)
    assert sleeve.call_bid[0] == pytest.approx(sleeve.put_ask[0], abs=1e-12)
    assert sleeve.premium[0] == pytest.approx(0.0, abs=1e-12)
    mid = 1 + sleeve.put_mid[0] - sleeve.call_mid[0]
    assert mid * 100 == pytest.approx(99.903658, abs=5e-6)
    assert sleeve.spread_paid[0] == pytest.approx(1 - mid, abs=1e-12)
    assert sleeve.values[1:] * 100 == pytest.approx([93.392905, 90.648243, 95.0], abs=5e-6)


@pytest.mark.parametrize("vol", [0.10, 0.30])
def test_example_9_a_collar_at_the_forward_is_cash(vol: float) -> None:
    share = math.exp(0.03 * 0.25)
    for final in (70.0, 100.0, 140.0):
        sleeve = protected_returns(
            _returns(100.0, 104.0, 91.0, final), rates=_flat(0.03, 3),
            volatility=_flat(vol, 3), strategy=Strategy("collar", share, share, 3, 0.0, 0.0),
            periods_per_year=PPY,
        )  # fmt: skip
        assert sleeve.put_mid[0] - sleeve.call_mid[0] == pytest.approx(0.0, abs=1e-14)
        assert sleeve.values[-1] - 1 == pytest.approx(0.00752820, abs=5e-9)


def test_example_10_the_rules_inputs() -> None:
    returns = np.array([0.02, -0.01, 0.03, -0.04, 0.015, 0.005])
    sigma = trailing_volatility(returns, window=6, periods_per_year=PPY)
    assert sigma.shape == (7,)
    assert np.isnan(sigma[:6]).all()
    assert sigma[6] == pytest.approx(0.087959, abs=5e-7)
    assert 1.2 * sigma[6] == pytest.approx(0.105551, abs=5e-7)
    assert cash_rate(np.array([0.0025]), periods_per_year=PPY)[0] == pytest.approx(
        0.02996256, abs=5e-9
    )


def test_the_trailing_window_uses_only_the_months_before() -> None:
    rng = np.random.default_rng(3)
    returns = rng.normal(0.005, 0.04, 30)
    sigma = trailing_volatility(returns, window=12, periods_per_year=PPY)
    changed = returns.copy()
    changed[20] = 0.3
    moved = trailing_volatility(changed, window=12, periods_per_year=PPY)
    assert moved[:21] == pytest.approx(sigma[:21], nan_ok=True)
    assert moved[21] != pytest.approx(sigma[21])
    assert sigma[12] == pytest.approx(np.log1p(returns[:12]).std(ddof=1) * math.sqrt(12))


def test_a_later_month_never_moves_an_earlier_roll() -> None:
    rng = np.random.default_rng(5)
    returns = rng.normal(0.006, 0.045, 24)
    kwargs = {"rates": _flat(0.02, 24), "volatility": _flat(0.18, 24), "periods_per_year": PPY,
              "strategy": Strategy("collar", 0.9, "zero_cost", 3, 0.1, 0.01)}  # fmt: skip
    base = protected_returns(returns, **kwargs)  # type: ignore[arg-type]
    changed = returns.copy()
    changed[-1] = -0.4
    moved = protected_returns(changed, **kwargs)  # type: ignore[arg-type]
    assert moved.returns[:-1] == pytest.approx(base.returns[:-1], abs=1e-15)
    assert moved.call_strike == pytest.approx(base.call_strike, abs=1e-15)
    assert moved.roll_dates.tolist() == list(range(0, 24, 3))


def test_the_paths_are_each_one_series() -> None:
    rng = np.random.default_rng(11)
    returns = rng.normal(0.005, 0.05, (4, 13))
    rates = rng.uniform(0.0, 0.04, (4, 14))
    vols = rng.uniform(0.12, 0.3, (4, 14))
    strategy = Strategy("collar", 0.92, "zero_cost", 6, 0.12, 0.01)
    together = protected_returns(returns, rates=rates, volatility=vols, strategy=strategy,
                                 periods_per_year=PPY)  # fmt: skip
    for i in range(4):
        alone = protected_returns(returns[i], rates=rates[i], volatility=vols[i],
                                  strategy=strategy, periods_per_year=PPY)  # fmt: skip
        assert together.returns[i] == pytest.approx(alone.returns, abs=1e-13)
        assert together.call_strike[i] == pytest.approx(alone.call_strike, abs=1e-11)
    assert together.returns.shape == (4, 13)
    assert together.values.shape == (4, 14)
    assert together.put_strike.shape == (4, 3)
    assert np.isnan(together.put_payoff[:, -1]).all()  # the last roll has not expired


def test_a_payoff_is_recorded_at_expiry() -> None:
    sleeve = protected_returns(
        _returns(100.0, 95.0, 80.0, 82.0, 85.0), rates=_flat(0.0, 4), volatility=_flat(0.2, 4),
        strategy=Strategy("put", 0.9, None, 2, 0.0, 0.0), periods_per_year=PPY,
    )  # fmt: skip
    assert sleeve.roll_dates.tolist() == [0, 2]  # none at the last date: nothing held after it
    assert sleeve.put_payoff[0] == pytest.approx((90 - 80) / (100 + 100 * sleeve.put_ask[0]))
    assert sleeve.put_payoff[1] == 0.0
    assert sleeve.put_strike.shape == (2,)
    assert sleeve.put_strike[1] == pytest.approx(0.9)


def test_a_stated_call_strike() -> None:
    sleeve = protected_returns(
        _returns(100.0, 130.0), rates=_flat(0.0, 1), volatility=_flat(0.2, 1),
        strategy=Strategy("collar", 0.9, 1.1, 1, 0.0, 0.0), periods_per_year=PPY,
    )  # fmt: skip
    units = 1 / (1 + sleeve.put_ask[0] - sleeve.call_bid[0])
    assert sleeve.values[1] == pytest.approx(units * (1.3 - 0.2))
    assert sleeve.call_payoff[0] == pytest.approx(units * 0.2)


@pytest.mark.parametrize(
    ("args", "match"),
    [(("swap", 0.9, None, 3, 0.1, 0.0), "strategy"),
     (("put", 0.0, None, 3, 0.1, 0.0), "put_strike"),
     (("put", 0.9, 1.1, 3, 0.1, 0.0), "no call"),
     (("collar", 0.9, None, 3, 0.1, 0.0), "call_strike"),
     (("collar", 0.9, 0.8, 3, 0.1, 0.0), "call_strike"),
     (("collar", 0.9, "cheap", 3, 0.1, 0.0), "zero_cost"),
     (("put", 0.9, None, 0, 0.1, 0.0), "roll_every"),
     (("put", 0.9, None, 3.0, 0.1, 0.0), "roll_every"),
     (("put", 0.9, None, 3, -0.1, 0.0), "skew"),
     (("put", 0.9, None, 3, 0.1, -0.01), "spread"),
     (("put", 0.9, None, 3, math.nan, 0.0), "skew")],
)  # fmt: skip
def test_a_strategy_is_refused(args: tuple[object, ...], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        Strategy(*args)  # type: ignore[arg-type]


def test_the_inputs_are_checked() -> None:
    strategy = Strategy("put", 0.9, None, 3, 0.1, 0.0)
    good = {"rates": _flat(0.02, 3), "volatility": _flat(0.2, 3), "strategy": strategy,
            "periods_per_year": PPY}  # fmt: skip
    with pytest.raises(ValidationError, match="at least one"):
        protected_returns(np.array([]), **{**good, "rates": _flat(0.02, 0),  # type: ignore[arg-type]
                                           "volatility": _flat(0.2, 0)})  # fmt: skip
    with pytest.raises(ValidationError, match="above -1"):
        protected_returns(np.array([0.1, -1.0, 0.0]), **good)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="volatility"):
        protected_returns(np.zeros(3), **{**good, "volatility": _flat(0.0, 3)})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="volatility"):
        protected_returns(np.zeros(3), **{**good, "volatility": _flat(math.nan, 3)})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="rates"):
        protected_returns(np.zeros(3), **{**good, "rates": _flat(math.inf, 3)})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="dates"):
        protected_returns(np.zeros(3), **{**good, "rates": _flat(0.02, 2)})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="periods_per_year"):
        protected_returns(np.zeros(3), **{**good, "periods_per_year": 0})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="window"):
        trailing_volatility(np.zeros(3), window=1, periods_per_year=PPY)
    with pytest.raises(ValidationError, match="above -1"):
        cash_rate(np.array([-1.0]), periods_per_year=PPY)


def test_no_zero_cost_collar_is_refused() -> None:
    with pytest.raises(ValidationError, match="worth less"):
        zero_cost_strike(spot=100.0, premium=50.0, time=0.25, rate=0.0, atm=0.2, skew=0.0,
                         spread=0.0, put_strike=90.0)  # fmt: skip
    with pytest.raises(ValidationError, match="beyond"):  # a volatility far beyond any market's
        zero_cost_strike(spot=100.0, premium=1e-3, time=1.0, rate=0.0, atm=5.0, skew=0.0,
                         spread=0.0, put_strike=50.0)  # fmt: skip


def test_a_window_longer_than_the_data_gives_no_volatility() -> None:
    assert np.isnan(trailing_volatility(np.zeros(3), window=6, periods_per_year=PPY)).all()


def test_paths_need_rates_that_fit_them() -> None:
    with pytest.raises(ValidationError, match="does not fit"):
        protected_returns(
            np.zeros((3, 2)), rates=np.zeros((2, 3)), volatility=_flat(0.2, 2),
            strategy=Strategy("put", 0.9, None, 1, 0.0, 0.0), periods_per_year=PPY,
        )  # fmt: skip
