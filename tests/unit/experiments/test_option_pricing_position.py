"""Positions in ``option_pricing``: legs combined, their payoff and Greeks (design note 17.7c).

The expected values are the note's hand examples, computed by an independent script (the
standard library's ``math`` only), not with qrlab: S = 100, sigma = 20 %, r = 2 %, q = 0, and
365 days under ACT/365F, so T = 1 exactly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import ExpiryProfile
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds._positions import summary_frame

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_option_pricing_position.toml"

_CONFIG = """
[experiment]
name = "position"
kind = "option_pricing"
hypothesis = "descriptive"

[inputs]

[parameters]
model = "{model}"
underlying = "A synthetic index"
currency = "EUR"
valuation_date = 2026-01-01
spot = 100.0
volatility = 0.20
day_count = "ACT/365F"
{extra}

[parameters.rates]
type = "flat"
rate = 0.02

{contracts}

{position}

[output]
directory = "{out}"
"""

_LEGS = {
    "call_95": ("call", 95),
    "call_105": ("call", 105),
    "put_90": ("put", 90),
    "call_110": ("call", 110),
    "call_100": ("call", 100),
    "put_100": ("put", 100),
}


def _contracts(names: list[str], expiry: str = "2027-01-01", extra: str = "") -> str:
    blocks = []
    for name in names:
        kind, strike = _LEGS[name]
        blocks.append(
            f'[[parameters.contracts]]\nname = "{name}"\ntype = "{kind}"\nstrike = {strike}\n'
            f"expiry = {expiry}\n{extra}"
        )
    return "\n".join(blocks)


def _position(legs: dict[str, float], underlying: float = 0.0) -> str:
    inner = ", ".join(f"{k} = {v}" for k, v in legs.items())
    return f"[parameters.position]\nunderlying = {underlying}\nlegs = {{ {inner} }}"


def _config(
    tmp: Path,
    name: str,
    legs: dict[str, float] | None,
    *,
    underlying: float = 0.0,
    model: str = "black_scholes",
    extra: str = "",
    contracts: str | None = None,
) -> Path:
    text = _CONFIG.format(
        model=model,
        extra=extra,
        contracts=contracts if contracts is not None else _contracts(list(_LEGS)),
        position="" if legs is None else _position(legs, underlying),
        out=(tmp / "results" / name).as_posix(),
    )
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(config: Path) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    return out, json.loads((out / "record.json").read_text(encoding="utf-8"))


def _summary(out: Path) -> dict[str, float]:
    frame = pd.read_csv(out / "position_summary.csv", index_col="measure")
    return {str(k): float(v) for k, v in frame["value"].items()}


_EXAMPLES = {
    "bull": ({"call_95": 1.0, "call_105": -1.0}, 0.0,
             {"cost": 4.908995, "delta": 0.193501, "gamma": -0.001954, "vega": -3.908528,
              "theta": 0.102031, "max_gain": 5.091005, "max_loss": -4.908995,
              "break_even_1": 99.908995}),
    "collar": ({"put_90": 1.0, "call_110": -1.0}, 1.0,
               {"cost": 98.080521, "delta": 0.375264, "gamma": -0.003882, "vega": -7.763461,
                "theta": 1.987428, "max_gain": 11.919479, "max_loss": -8.080521,
                "break_even_1": 98.080521}),
    "straddle": ({"call_100": 1.0, "put_100": 1.0}, 0.0,
                 {"cost": 15.851942, "delta": 0.158519, "gamma": 0.039104, "vega": 78.208539,
                  "theta": -7.820854, "max_loss": -15.851942, "break_even_1": 84.148058,
                  "break_even_2": 115.851942}),
    "forward": ({"call_100": 1.0, "put_100": -1.0}, 0.0,
                {"cost": 1.980133, "delta": 1.0, "gamma": 0.0, "vega": 0.0,
                 "theta": -1.960397, "max_loss": -101.980133, "break_even_1": 101.980133}),
}  # fmt: skip


@pytest.mark.parametrize("example", list(_EXAMPLES))
def test_the_notes_examples_through_the_kind(tmp_path: Path, example: str) -> None:
    legs, underlying, expected = _EXAMPLES[example]
    out, record = _run(_config(tmp_path, example, legs, underlying=underlying))
    summary = _summary(out)
    for measure, value in expected.items():
        assert summary[measure] == pytest.approx(value, abs=5e-7), measure
    assert summary["theta_per_day"] == pytest.approx(summary["theta"] / 365, rel=1e-12)
    for table in ("position", "position_summary"):
        assert record["outputs"][f"{table}.csv"]["tag"] == "descriptive"


def test_an_unbounded_side_is_empty_and_says_so(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, "straddle", {"call_100": 1.0, "put_100": 1.0}))
    frame = pd.read_csv(out / "position_summary.csv", index_col="measure",
                        keep_default_na=False, na_values=[""])  # fmt: skip
    rows = frame.to_dict("index")
    assert math.isnan(float(rows["max_gain"]["value"]))
    assert "unbounded" in str(rows["max_gain"]["note"])
    assert "face value" in str(rows["break_even_1"]["note"])
    assert list(frame.index) == [
        "cost", "delta", "gamma", "vega", "theta", "theta_per_day", "max_gain", "max_loss",
        "break_even_1", "break_even_2",
    ]  # fmt: skip


def test_the_position_table_runs_over_the_profiles_spots_and_the_strikes(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, "collar", {"put_90": 1.0, "call_110": -1.0}, underlying=1.0))
    position = pd.read_csv(out / "position.csv", index_col="spot")
    grid = np.linspace(50.0, 150.0, 41)
    expected = np.unique(np.concatenate([grid, [90.0, 110.0]]))
    np.testing.assert_array_equal(position.index.to_numpy(), expected)
    assert list(position.columns) == [
        "value",
        "payoff_at_expiry",
        "profit_at_expiry",
        "delta",
        "gamma",
        "vega",
        "theta",
    ]
    payoff = np.clip(position.index.to_numpy(), 90.0, 110.0)
    np.testing.assert_allclose(position["payoff_at_expiry"].to_numpy(), payoff, atol=1e-12)
    cost = _summary(out)["cost"]
    np.testing.assert_allclose(position["profit_at_expiry"].to_numpy(), payoff - cost, atol=1e-12)
    middle = position.loc[100.0]
    assert middle["value"] == pytest.approx(98.080521, abs=5e-7)
    assert middle["delta"] == pytest.approx(0.375264, abs=5e-7)


def test_the_position_is_the_profiles_summed(tmp_path: Path) -> None:
    legs = {"call_95": 2.0, "put_90": -0.5, "call_110": 1.5}
    out, _ = _run(_config(tmp_path, "mixed", legs, underlying=0.25))
    position = pd.read_csv(out / "position.csv", index_col="spot")
    profiles = pd.read_csv(out / "profiles.csv", index_col="spot")
    spots = profiles[profiles["contract"] == "call_95"].index
    for column in ("value", "delta", "gamma", "vega"):
        total = np.zeros(len(spots))
        for name, quantity in legs.items():
            own = profiles[profiles["contract"] == name]
            total += quantity * own.loc[spots, column].to_numpy(dtype=np.float64)
        if column == "value":
            total += 0.25 * spots.to_numpy(dtype=np.float64)
        elif column == "delta":
            total += 0.25
        got = position.loc[spots, column].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(got, total, rtol=1e-12, atol=1e-12)


def test_the_checks_hold_the_position_and_the_forward(tmp_path: Path) -> None:
    out, record = _run(_config(tmp_path, "forward", {"call_100": 1.0, "put_100": -1.0}))
    checks = pd.read_csv(out / "checks.csv", index_col="id")
    assert checks["passed"].all()
    rows = checks[checks["check"].isin(["position", "forward"])]
    assert set(rows["check"]) == {"position", "forward"}
    forward = checks.loc["forward: value of call_100 - put_100"]
    assert forward["second_route"] == pytest.approx(100 - 100 * math.exp(-0.02), rel=1e-12)
    assert abs(forward["difference"]) <= 1e-12 * 100
    for greek in ("gamma", "vega"):
        row = checks.loc[f"forward: {greek} of call_100 - put_100"]
        assert row["second_route"] == 0.0
        assert abs(row["value"]) <= 1e-12
    assert record["scalars"]["checks_failed"]["value"] == 0
    assert "at face value" in record["notice"]


def test_no_forward_check_without_a_matching_pair(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, "straddle", {"call_100": 1.0, "put_100": 1.0}))
    checks = pd.read_csv(out / "checks.csv", index_col="id")
    assert "forward" not in set(checks["check"])
    assert (checks[checks["check"] == "position"]["passed"]).all()


def test_the_other_tables_do_not_change(tmp_path: Path) -> None:
    plain, _ = _run(_config(tmp_path, "plain", None))
    held, _ = _run(_config(tmp_path, "held", {"call_95": 1.0, "call_105": -1.0}))
    for name in ("prices.csv", "profiles.csv"):
        assert (plain / name).read_bytes() == (held / name).read_bytes()
    before = pd.read_csv(plain / "checks.csv", index_col="id")
    after = pd.read_csv(held / "checks.csv", index_col="id")
    pd.testing.assert_frame_equal(after.loc[before.index], before)
    assert not (plain / "position.csv").exists()


def test_a_black76_position_holds_options_only(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, "b76", {"call_95": 1.0, "call_105": -1.0}, model="black76"))
    prices = pd.read_csv(out / "prices.csv", index_col="contract")["price"].to_dict()
    summary = _summary(out)
    assert summary["cost"] == pytest.approx(
        float(prices["call_95"]) - float(prices["call_105"]), rel=1e-12
    )
    with pytest.raises(ValidationError, match="futures"):
        validate_experiment(
            _config(tmp_path, "b76u", {"call_95": 1.0}, underlying=1.0, model="black76"),
            kinds=KINDS,
        )


def test_a_dividend_yield_moves_the_value_not_the_payoff(tmp_path: Path) -> None:
    extra = '[parameters.dividends]\ntype = "yield"\nrate = 0.03'
    out, _ = _run(_config(tmp_path, "yield", {"put_90": 1.0}, underlying=1.0, extra=extra))
    summary = _summary(out)
    put = pd.read_csv(out / "prices.csv", index_col="contract").to_dict("index")["put_90"]
    assert summary["cost"] == pytest.approx(100 + float(put["price"]), rel=1e-12)
    assert summary["delta"] == pytest.approx(1 + float(put["delta"]), rel=1e-12)
    assert summary["max_loss"] == pytest.approx(90 - summary["cost"], abs=1e-12)


@pytest.mark.parametrize(
    ("legs", "underlying", "contracts", "extra", "message"),
    [
        ({"call_999": 1.0}, 0.0, None, "", "not a contract of the run"),
        ({}, 1.0, None, "", "at least one leg"),
        ({"call_95": 0.0}, 0.0, None, "", "non-zero"),
        (
            {"call_95": 1.0, "call_105": -1.0},
            0.0,
            _contracts(["call_95"]) + "\n" + _contracts(["call_105"], expiry="2027-06-01"),
            "",
            "same expiry",
        ),
        ({"call_95": 1.0}, 0.0, None, 'method = "binomial"\nsteps = 50', "closed forms"),
        (
            {"call_95": 1.0},
            0.0,
            _contracts(["call_95"], extra='barrier = { type = "down_and_out", level = 80 }\n'),
            'method = "crank_nicolson"\n[parameters.grid]\nspot_steps = 100\ntime_steps = 50',
            "closed forms",
        ),
    ],
)
def test_refusals(
    tmp_path: Path,
    legs: dict[str, float],
    underlying: float,
    contracts: str | None,
    extra: str,
    message: str,
) -> None:
    path = _config(tmp_path, "bad", legs, underlying=underlying, contracts=contracts, extra=extra)
    with pytest.raises(ValidationError, match=message):
        validate_experiment(path, kinds=KINDS)


def test_heston_and_monte_carlo_refuse_a_position(tmp_path: Path) -> None:
    heston = _CONFIG.format(
        model="heston",
        extra="",
        contracts=_contracts(["call_95"]),
        position=_position({"call_95": 1.0}),
        out=(tmp_path / "results" / "h").as_posix(),
    ).replace("volatility = 0.20\n", "")
    heston = heston.replace(
        "[output]",
        "[parameters.heston]\nv0 = 0.04\nkappa = 1.5\ntheta = 0.04\nsigma = 0.3\nrho = -0.7\n\n"
        "[output]",
    )
    path = tmp_path / "h.toml"
    path.write_text(heston, encoding="utf-8")
    with pytest.raises(ValidationError, match="closed forms"):
        validate_experiment(path, kinds=KINDS)
    extra = (
        'method = "monte_carlo"\n[parameters.monte_carlo]\npaths = 4096\ngenerator = "pseudo"\n'
        "antithetic = true\ncontrol_variate = false"
    )
    with pytest.raises(ValidationError, match="closed forms"):
        validate_experiment(_config(tmp_path, "mc", {"call_95": 1.0}, extra=extra), kinds=KINDS)


def test_an_exotic_leg_is_refused(tmp_path: Path) -> None:
    contracts = _contracts(["call_95"], extra='payoff = { kind = "digital", pays = "asset" }\n')
    path = _config(tmp_path, "digital", {"call_95": 1.0}, contracts=contracts)
    with pytest.raises(ValidationError, match="European call or put"):
        validate_experiment(path, kinds=KINDS)


def test_the_example(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(tmp_path / "out").as_posix()}"' + text[end + 1 :]
    path = tmp_path / "example.toml"
    path.write_text(text, encoding="utf-8")
    out, record = _run(path)
    assert record["scalars"]["checks_failed"]["value"] == 0
    summary = _summary(out)
    assert summary["delta"] < 1.0  # the collar holds less than the index alone
    assert math.isfinite(summary["max_gain"])
    assert math.isfinite(summary["max_loss"])


def test_a_position_that_is_not_a_table_or_has_no_finite_underlying(tmp_path: Path) -> None:
    bad = _config(tmp_path, "text", None)
    text = bad.read_text(encoding="utf-8")
    line = 'day_count = "ACT/365F"\n'
    bad.write_text(text.replace(line, line + 'position = "collar"\n'), encoding="utf-8")
    with pytest.raises(ValidationError, match="position must be a table"):
        validate_experiment(bad, kinds=KINDS)
    infinite = _config(tmp_path, "inf", {"call_95": 1.0})
    infinite.write_text(
        infinite.read_text(encoding="utf-8").replace("underlying = 0.0", "underlying = inf"),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="finite number"):
        validate_experiment(infinite, kinds=KINDS)


def test_the_summary_notes_a_stretch_of_zero_profit() -> None:
    now = {"value": 0.0, "delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0,
           "theta_per_day": 0.0}  # fmt: skip
    closed = summary_frame(now, ExpiryProfile(10.0, 0.0, (0.0, 95.0, 120.0), ((0.0, 95.0),)))
    notes = closed["note"].to_dict()
    assert str(notes["break_even_1"]).startswith("the profit is zero from 0 to 95")
    assert str(notes["break_even_2"]).startswith("the profit is zero from 0 to 95")
    assert str(notes["break_even_3"]).startswith("the profit is zero here")
    open_ = summary_frame(now, ExpiryProfile(0.0, -10.0, (105.0,), ((105.0, math.inf),)))
    assert str(open_["note"].to_dict()["break_even_1"]).startswith("the profit is zero from 105 on")
