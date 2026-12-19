"""The backtest lab's rules on the hand examples of design note 22.10b, and no look-ahead."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.lab.strategies import (
    Estimated,
    Estimation,
    FixedWeights,
    Limits,
    Momentum,
    Rule,
    Trend,
    VolatilityTarget,
    decide,
    nearest,
    shrunk_means,
    targets,
)

NAMES = ["A", "B", "C", "CASH"]
GROWING = Estimation("growing", 12, "sample", None)
FREE = Limits(None, {}, {})


def _frame(**columns: list[float]) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.date_range("2020-01-31", periods=n, freq="ME"))


def _random(rng: np.random.Generator, n: int = 60) -> pd.DataFrame:
    values = rng.normal([0.006, 0.004, 0.003, 0.001], [0.05, 0.03, 0.02, 0.001], (n, 4))
    return pd.DataFrame(
        values, index=pd.date_range("2015-01-31", periods=n, freq="ME"), columns=NAMES
    )


def _weights(rule: Rule, frame: pd.DataFrame, limits: Limits = FREE) -> dict[str, float]:
    made = decide(rule, frame, estimation=GROWING, limits=limits, risk_free=None)
    return {str(k): float(v) for k, v in made.weights.items()}


# --- momentum


def test_momentum_and_the_skipped_month() -> None:
    frame = _frame(A=[0.10, 0.0, -0.05], B=[0.02, 0.02, 0.02])
    assert _weights(Momentum(("A", "B"), 3, 0, 1, None), frame) == {"A": 0.0, "B": 1.0}
    assert _weights(Momentum(("A", "B"), 3, 1, 1, None), frame) == {"A": 1.0, "B": 0.0}


def test_dual_momentum_slots_go_to_the_defensive_block() -> None:
    frame = _frame(A=[0.05], B=[0.01], C=[-0.10], CASH=[0.02])
    rule = Momentum(("A", "B", "C"), 1, 0, 2, "CASH")
    assert _weights(rule, frame) == {"A": 0.5, "B": 0.0, "C": 0.0, "CASH": 0.5}


def test_equal_returns_send_dual_momentum_to_the_defensive_block() -> None:
    frame = _frame(A=[0.01, 0.01], B=[0.01, 0.01], CASH=[0.01, 0.01])
    assert _weights(Momentum(("A", "B"), 2, 0, 1, "CASH"), frame)["CASH"] == 1.0


def test_ties_keep_the_stated_order() -> None:
    frame = _frame(A=[0.01], B=[0.01])
    assert _weights(Momentum(("B", "A"), 1, 0, 1, None), frame) == {"A": 0.0, "B": 1.0}


# --- trend


def test_moving_average() -> None:
    rule = Trend({"A": 1.0}, "moving_average", 3, "CASH")
    frame = _frame(A=[0.10, -0.10, 0.10], CASH=[0.0, 0.0, 0.0])
    assert rule.needs(GROWING) == 2  # three levels are two returns
    assert _weights(rule, frame.iloc[:2])["CASH"] == 1.0  # 99 against a mean of 103
    assert _weights(rule, frame)["A"] == 1.0  # 108.9 against 105.97


def test_trailing_return_block_by_block() -> None:
    rule = Trend({"A": 0.6, "B": 0.3, "CASH": 0.1}, "trailing_return", 2, "CASH")
    frame = _frame(A=[0.10, -0.05], B=[0.10, -0.10], CASH=[0.0, 0.0])
    assert _weights(rule, frame) == pytest.approx({"A": 0.6, "B": 0.0, "CASH": 0.4})


# --- volatility target


def test_volatility_target_hand_example() -> None:
    frame = _frame(A=[0.02, -0.02], CASH=[0.0, 0.0])
    annual = 0.02 * math.sqrt(2) * math.sqrt(12)
    assert annual == pytest.approx(0.09798, abs=1e-5)
    rule = VolatilityTarget({"A": 1.0}, annual / 2, 2, 1.0, "CASH")
    assert _weights(rule, frame) == pytest.approx({"A": 0.5, "CASH": 0.5})
    # a calm market is held to the stated maximum, never beyond
    assert _weights(replace(rule, target=0.5), frame) == {"A": 1.0, "CASH": 0.0}
    assert _weights(replace(rule, target=0.5, maximum=0.8), frame)["A"] == pytest.approx(0.8)


def test_volatility_target_on_a_constant_mix_holds_the_maximum() -> None:
    frame = _frame(A=[0.01, 0.01, 0.01], CASH=[0.0, 0.0, 0.0])
    rule = VolatilityTarget({"A": 1.0}, 0.1, 3, 0.9, "CASH")
    assert _weights(rule, frame)["A"] == pytest.approx(0.9)


# --- estimated rules


def test_inverse_volatility() -> None:
    frame = _frame(A=[0.02, -0.02] * 6, B=[0.04, -0.04] * 6)
    rule = Estimated("inverse_volatility", ("A", "B"))
    assert _weights(rule, frame) == pytest.approx({"A": 2 / 3, "B": 1 / 3})


def test_shrunk_means() -> None:
    means = pd.Series({"A": 0.01, "B": 0.03})
    assert shrunk_means(means, 0.5).to_list() == pytest.approx([0.015, 0.025])
    assert shrunk_means(means, 0.0).equals(means)
    assert shrunk_means(means, 1.0).to_list() == pytest.approx([0.02, 0.02])


def test_risk_budgets_are_met(rng: np.random.Generator) -> None:
    frame = _random(rng)
    budgets = {"A": 0.5, "B": 0.3, "C": 0.2}
    rule = Estimated("risk_budget", ("A", "B", "C"), budgets=budgets)
    made = decide(rule, frame, estimation=GROWING, limits=FREE, risk_free=None)
    w = made.weights[list(budgets)].to_numpy()
    sigma = np.cov(frame[list(budgets)].to_numpy(), rowvar=False)
    share = w * (sigma @ w) / float(w @ sigma @ w)
    assert list(share) == pytest.approx(list(budgets.values()), abs=1e-7)


def test_maximum_sharpe_falls_back_when_nothing_is_expected_to_gain(
    rng: np.random.Generator,
) -> None:
    frame = _random(rng)
    frame[["A", "B"]] -= 0.05  # both lose to cash in every estimate
    rule = Estimated("maximum_sharpe", ("A", "B"), shrinkage=0.5)
    made = decide(rule, frame, estimation=GROWING, limits=FREE, risk_free="CASH")
    least = _weights(Estimated("minimum_variance", ("A", "B")), frame)
    assert made.fallback
    assert made.weights.to_dict() == pytest.approx(least)


def test_maximum_sharpe_matches_the_closed_form() -> None:
    # an inner solution, so the weights are proportional to the inverse covariance times the means
    rng = np.random.default_rng(1)
    frame = _random(rng, 240)
    x = frame[["A", "B"]].to_numpy()
    cash = frame["CASH"].to_numpy()
    x = x - x.mean(axis=0) + np.array([0.008, 0.006]) + cash.mean()
    frame[["A", "B"]] = x
    excess = (x - cash[:, None]).mean(axis=0)
    raw = np.linalg.solve(np.cov(x, rowvar=False), excess)
    assert (raw > 0).all()
    rule = Estimated("maximum_sharpe", ("A", "B"), shrinkage=0.0)
    made = decide(rule, frame, estimation=GROWING, limits=FREE, risk_free="CASH")
    assert not made.fallback
    assert made.weights[["A", "B"]].to_list() == pytest.approx(list(raw / raw.sum()), abs=1e-6)


def test_maximum_sharpe_needs_the_risk_free_block(rng: np.random.Generator) -> None:
    with pytest.raises(ValidationError, match="risk-free"):
        _weights(Estimated("maximum_sharpe", ("A", "B"), shrinkage=0.0), _random(rng))


def test_a_rolling_window_forgets(rng: np.random.Generator) -> None:
    frame = _random(rng)
    rolling = Estimation("rolling", 24, "sample", None)
    rule = Estimated("minimum_variance", ("A", "B", "C"))
    changed = frame.copy()
    changed["A"] = np.where(np.arange(len(frame)) < 36, frame["A"] * 3, frame["A"])
    before = decide(rule, frame, estimation=rolling, limits=FREE, risk_free=None).weights
    after = decide(rule, changed, estimation=rolling, limits=FREE, risk_free=None).weights
    pd.testing.assert_series_equal(before, after)
    assert _weights(rule, changed) != pytest.approx(_weights(rule, frame))


@pytest.mark.parametrize("covariance", ["sample", "ledoit_wolf", "ewma"])
def test_every_covariance(covariance: str, rng: np.random.Generator) -> None:
    estimation = Estimation("growing", 12, covariance, 0.94 if covariance == "ewma" else None)
    made = decide(Estimated("hrp", ("A", "B", "C")), _random(rng), estimation=estimation,
                  limits=FREE, risk_free=None)  # fmt: skip
    assert float(made.weights.sum()) == pytest.approx(1.0)


def test_a_block_with_no_variance_is_refused_by_name() -> None:
    frame = _frame(A=[0.0] * 12, B=[0.01, 0.02] * 6)
    with pytest.raises(ValidationError, match=r"A.*no variance"):
        _weights(Estimated("inverse_volatility", ("A", "B")), frame)


# --- limits


def test_nearest_weights_within_the_limits() -> None:
    raw = pd.Series({"A": 0.7, "B": 0.3, "C": 0.0})
    out = nearest(raw, Limits(0.5, {}, {}), defensive=None)
    assert out.to_list() == pytest.approx([0.5, 0.4, 0.1], abs=1e-7)


def test_weights_inside_the_limits_are_left_alone() -> None:
    raw = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    assert nearest(raw, Limits(0.5, {}, {"g": (("A", "B"), 0.0, 0.8)}), defensive=None) is raw


def test_the_cap_spares_the_defensive_block_and_a_bound_does_not() -> None:
    frame = _frame(A=[-0.1], B=[-0.1], CASH=[0.0])
    rule = Momentum(("A", "B"), 1, 0, 1, "CASH")
    assert _weights(rule, frame, Limits(0.4, {}, {}))["CASH"] == 1.0
    bounded = _weights(rule, frame, Limits(None, {"CASH": (0.0, 0.6)}, {}))
    assert bounded == pytest.approx({"A": 0.2, "B": 0.2, "CASH": 0.6}, abs=1e-7)


def test_optimisers_solve_with_the_limits(rng: np.random.Generator) -> None:
    frame = _random(rng)
    limits = Limits(0.5, {"A": (0.2, 1.0)}, {"AB": (("A", "B"), 0.0, 0.6)})
    for method in ("minimum_variance", "maximum_diversification"):
        w = _weights(Estimated(method, ("A", "B", "C")), frame, limits)
        assert max(w.values()) <= 0.5 + 1e-8
        assert w["A"] >= 0.2 - 1e-8
        assert w["A"] + w["B"] <= 0.6 + 1e-8


def test_every_weight_at_its_limit() -> None:
    out = nearest(pd.Series({"A": 1.0, "B": 0.0}), Limits(0.5, {}, {}), defensive=None)
    assert out.to_list() == pytest.approx([0.5, 0.5])


def test_limits_nothing_can_meet() -> None:
    with pytest.raises(ValidationError, match="limits"):
        nearest(pd.Series({"A": 0.5, "B": 0.5}), Limits(0.4, {}, {}), defensive=None)


@pytest.mark.parametrize(
    "limits",
    [Limits(None, {"Z": (0.1, 1.0)}, {}), Limits(None, {}, {"g": (("Y", "Z"), 0.1, 1.0)})],
)
def test_a_minimum_on_a_block_never_held(limits: Limits) -> None:
    with pytest.raises(ValidationError, match="never held"):
        nearest(pd.Series({"A": 0.5, "B": 0.5}), limits, defensive=None)


def test_typed_weights_are_left_as_typed() -> None:
    frame = _frame(A=[0.01], B=[0.01])
    assert _weights(FixedWeights({"A": 0.9, "B": 0.1}), frame, Limits(0.5, {}, {}))["A"] == 0.9


# --- decisions through time

EVERY_RULE: dict[str, Rule] = {
    "fixed": FixedWeights({"A": 0.6, "B": 0.4}),
    "volatility_target": VolatilityTarget({"A": 0.6, "B": 0.4}, 0.05, 12, 1.0, "CASH"),
    "moving_average": Trend({"A": 0.5, "B": 0.5}, "moving_average", 10, "CASH"),
    "trailing_return": Trend({"A": 0.5, "B": 0.5}, "trailing_return", 10, "CASH"),
    "momentum": Momentum(("A", "B", "C"), 12, 1, 2, None),
    "dual_momentum": Momentum(("A", "B", "C"), 6, 0, 1, "CASH"),
    "inverse_volatility": Estimated("inverse_volatility", ("A", "B", "C")),
    "risk_budget": Estimated(
        "risk_budget", ("A", "B", "C"), budgets={"A": 0.2, "B": 0.3, "C": 0.5}
    ),
    "minimum_variance": Estimated("minimum_variance", ("A", "B", "C")),
    "maximum_diversification": Estimated("maximum_diversification", ("A", "B", "C")),
    "hrp": Estimated("hrp", ("A", "B", "C")),
    "maximum_sharpe": Estimated("maximum_sharpe", ("A", "B", "C"), shrinkage=0.5),
}


def _targets(frame: pd.DataFrame, rule: Rule, first: int, every: int) -> pd.DataFrame:
    return targets(frame, rule, first=first, every=every, estimation=GROWING,
                   limits=Limits(0.6, {}, {}), risk_free="CASH")[0]  # fmt: skip


@pytest.mark.parametrize("name", EVERY_RULE)
def test_no_look_ahead(name: str, rng: np.random.Generator) -> None:
    frame = _random(rng)
    made = _targets(frame, EVERY_RULE[name], 12, 3)
    cut = 30  # every month after the 30th is replaced
    changed = frame.copy()
    other = rng.normal(-0.05, 0.1, (len(frame) - cut, 4)).clip(-0.9)
    changed.iloc[cut:] = other
    again = _targets(changed, EVERY_RULE[name], 12, 3)
    past = made.index <= frame.index[cut - 1]
    assert past.sum() == 7
    pd.testing.assert_frame_equal(made[past], again[past], check_exact=True)
    if name != "fixed":
        assert not made[~past].equals(again[~past])
    assert np.allclose(made.sum(axis=1), 1.0)
    assert (made.to_numpy() >= 0).all()


def test_decisions_fall_every_so_many_months(rng: np.random.Generator) -> None:
    frame = _random(rng)
    made = _targets(frame, EVERY_RULE["momentum"], 12, 6)
    assert list(made.index) == list(frame.index[[11, 17, 23, 29, 35, 41, 47, 53, 59]])


def test_a_first_decision_without_its_history(rng: np.random.Generator) -> None:
    with pytest.raises(ValidationError, match="12 months"):
        _targets(_random(rng), EVERY_RULE["momentum"], 11, 1)
    with pytest.raises(ValidationError, match="12 months"):
        _weights(EVERY_RULE["momentum"], _random(rng, 11))


def test_an_estimated_rule_needs_the_estimation(rng: np.random.Generator) -> None:
    with pytest.raises(ValidationError, match="give estimation"):
        EVERY_RULE["hrp"].needs(None)


BAD: list[Callable[[], object]] = [
    lambda: Momentum(("A",), 3, 3, 1, None),
    lambda: Momentum(("A", "B"), 3, 0, 3, None),
    lambda: Momentum(("A", "CASH"), 3, 0, 1, "CASH"),
    lambda: Momentum(("A", "A"), 3, 0, 1, None),
    lambda: Trend({"A": 1.0}, "moving_average", 1, "CASH"),
    lambda: Trend({"A": 1.0}, "other", 3, "CASH"),
    lambda: Trend({"A": 0.9}, "trailing_return", 3, "CASH"),
    lambda: Trend({"A": -0.1, "B": 1.1}, "trailing_return", 3, "CASH"),
    lambda: VolatilityTarget({"A": 1.0}, 0.0, 12, 1.0, "CASH"),
    lambda: VolatilityTarget({"A": 1.0}, 0.1, 1, 1.0, "CASH"),
    lambda: VolatilityTarget({"A": 1.0}, 0.1, 12, 1.5, "CASH"),
    lambda: VolatilityTarget({"A": 0.5, "CASH": 0.5}, 0.1, 12, 1.0, "CASH"),
    lambda: Estimated("other", ("A",)),
    lambda: Estimated("risk_budget", ("A", "B")),
    lambda: Estimated("risk_budget", ("A", "B"), budgets={"A": 1.0}),
    lambda: Estimated("risk_budget", ("A", "B"), budgets={"A": 1.0, "B": 0.0}),
    lambda: Estimated("risk_budget", ("A", "B"), budgets={"A": 0.5, "B": 0.4}),
    lambda: Estimated("hrp", ("A", "B"), budgets={"A": 0.5, "B": 0.5}),
    lambda: Estimated("maximum_sharpe", ("A", "B")),
    lambda: Estimated("maximum_sharpe", ("A", "B"), shrinkage=1.5),
    lambda: Estimation("growing", 1, "sample", None),
    lambda: Estimation("other", 12, "sample", None),
    lambda: Estimation("growing", 12, "other", None),
    lambda: Estimation("growing", 12, "ewma", None),
    lambda: Estimation("growing", 12, "ewma", 1.0),
    lambda: Estimation("growing", 12, "sample", 0.9),
    lambda: Limits(0.0, {}, {}),
]


@pytest.mark.parametrize("bad", BAD)
def test_settings_that_are_refused(bad: Callable[[], object]) -> None:
    with pytest.raises(ValidationError):
        bad()
