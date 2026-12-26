"""A real portfolio against a mix of blocks (design note 22.19b): the note's hand month.

800 of 1,000 EUR in a world fund, 200 in cash. The fund makes 3.53 %, its block 4 %, cash's 0.2 %;
100 EUR more bought half-way for 1 EUR. The reference is all in the world block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qrlab.attribution import attribute_by_class, attribute_holdings, said_in_blocks
from qrlab.core.errors import ValidationError

BLOCKS = ["world", "cash"]
SHARES = {"FUND": {"world": 1.0}, "EUR": {"cash": 1.0}}
CLASSES = {"world": "equity", "cash": "cash"}
MONTH = pd.DatetimeIndex(["2026-02-28"])


def _frame(values: list[float], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([values], index=MONTH, columns=columns)


def test_the_hand_month() -> None:
    held = ["FUND", "EUR"]
    found = attribute_holdings(
        _frame([0.02974, 0.0], held),
        pd.Series([-0.001], index=MONTH),
        _frame([0.8, 0.2], held),
        _frame([0.0353, 0.0], held),
        _frame([1.0, 0.0], BLOCKS),
        _frame([0.04, 0.002], BLOCKS),
        _frame([0.0, 0.0], BLOCKS),
        shares=SHARES, classes=CLASSES, currencies=dict.fromkeys(BLOCKS, "EUR"),
    )  # fmt: skip
    points = (found.by_period.iloc[0] * 100).to_dict()
    assert points["weights", "equity"] == pytest.approx(0.0, abs=1e-12)
    assert points["weights", "cash"] == pytest.approx(-0.76)
    assert points["funds", "FUND"] == pytest.approx(-0.376)
    assert points["funds", "EUR"] == pytest.approx(-0.04)
    assert points["costs", ""] == pytest.approx(-0.1)
    assert points["moves", ""] == pytest.approx(0.15)
    assert sum(points.values()) == pytest.approx(-1.126)
    assert found.portfolio_return == pytest.approx(0.02874)
    assert found.active_return == pytest.approx(-0.01126)


def test_a_portfolio_that_never_moves_and_is_its_blocks(rng: np.random.Generator) -> None:
    """Funds that are their blocks, no trades and no costs: the numbers of 22.19."""
    index = pd.date_range("2020-01-31", periods=24, freq="ME")
    blocks = ["a", "b", "c"]
    local = pd.DataFrame(rng.normal(0.005, 0.03, (24, 3)), index=index, columns=blocks)
    exchange = pd.DataFrame(0.0, index=index, columns=blocks)
    exchange["b"] = rng.normal(0.0, 0.02, 24)
    base = (1 + local) * (1 + exchange) - 1
    raw = rng.uniform(0.1, 1.0, (24, 2))
    weights = pd.DataFrame(raw / raw.sum(axis=1, keepdims=True), index=index, columns=["F", "G"])
    shares = {"F": {"a": 0.25, "b": 0.75}, "G": {"c": 1.0}}
    own = pd.DataFrame({"F": 0.25 * base["a"] + 0.75 * base["b"], "G": base["c"]})
    reference = pd.DataFrame([[0.6, 0.0, 0.4]] * 24, index=index, columns=blocks)
    kinds = {"a": "equity", "b": "equity", "c": "bond"}
    money = {"a": "EUR", "b": "USD", "c": "EUR"}
    found = attribute_holdings(
        weights * own, pd.Series(0.0, index=index), weights, own, reference, local, exchange,
        shares=shares, classes=kinds, currencies=money,
    )  # fmt: skip
    plain = attribute_by_class(
        said_in_blocks(weights, shares, blocks), reference, local, exchange,
        classes=kinds, currencies=money, portfolio_cost=0.0, benchmark_cost=0.0,
    )  # fmt: skip
    labels = list(plain.totals.index)
    assert found.totals[labels].tolist() == pytest.approx(plain.totals.tolist(), abs=1e-12)
    rest = found.totals.drop(labels)
    assert rest.abs().max() < 1e-12
    assert found.totals.sum() == pytest.approx(found.active_return, abs=1e-12)


def test_random_months_add_up_and_link(rng: np.random.Generator) -> None:
    index = pd.date_range("2020-01-31", periods=30, freq="ME")
    held = ["F", "G"]
    weights = pd.DataFrame({"F": 0.7, "G": 0.3}, index=index)
    own = pd.DataFrame(rng.normal(0.01, 0.04, (30, 2)), index=index, columns=held)
    parts = weights * own + rng.normal(0.0, 0.002, (30, 2))
    local = pd.DataFrame(rng.normal(0.01, 0.04, (30, 2)), index=index, columns=BLOCKS)
    local.loc[index[:5], "cash"] = np.nan  # held by nobody then
    weights.loc[index[:5]] = [1.0, 0.0]
    reference = pd.DataFrame([[1.0, 0.0]] * 30, index=index, columns=BLOCKS)
    found = attribute_holdings(
        parts, pd.Series(-0.0005, index=index), weights, own, reference, local,
        pd.DataFrame(0.0, index=index, columns=BLOCKS),
        shares={"F": {"world": 1.0}, "G": {"cash": 1.0}}, classes=CLASSES,
        currencies=dict.fromkeys(BLOCKS, "EUR"),
    )  # fmt: skip
    assert found.portfolio_return == pytest.approx(
        float(np.prod(1 + parts.sum(axis=1) - 0.0005)) - 1
    )
    assert found.totals.sum() == pytest.approx(found.active_return, abs=1e-12)


def test_a_holding_without_blocks_is_refused_only_when_held() -> None:
    weights = _frame([0.8, 0.0], ["FUND", "GOLD"])
    assert said_in_blocks(weights, SHARES, BLOCKS)["world"].tolist() == [0.8]
    with pytest.raises(ValidationError, match=r"\['GOLD'\] have no blocks"):
        said_in_blocks(_frame([0.8, 0.2], ["FUND", "GOLD"]), SHARES, BLOCKS)
    with pytest.raises(ValidationError, match="the same, in the same order"):
        attribute_holdings(
            _frame([0.0], ["FUND"]), pd.Series([0.0], index=MONTH), weights, weights,
            _frame([1.0, 0.0], BLOCKS), _frame([0.0, 0.0], BLOCKS), _frame([0.0, 0.0], BLOCKS),
            shares=SHARES, classes=CLASSES, currencies=dict.fromkeys(BLOCKS, "EUR"),
        )  # fmt: skip
