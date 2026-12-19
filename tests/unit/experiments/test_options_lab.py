"""Kind ``options_lab``: the note's hand examples, its tables and its checks (22.10c)."""

from __future__ import annotations

import copy
import json
import math
import tomllib
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from frame_helpers import number
from qrlab.cli import main
from qrlab.core.errors import ValidationError
from qrlab.derivatives import ClosedForm, Market, Measures, OptionContract
from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS, _options_lab, options_lab
from qrlab.experiments.schema import check_parameters

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs/experiments/example_options_lab.toml"
KIND = KINDS["options_lab"]

BASE: dict[str, Any] = {
    "underlying": "share_x",
    "currency": "EUR",
    "valuation_date": date(2026, 1, 1),
    "spot": 100.0,
    "contract_size": 1,
    "units_held": 0,
    "day_count": "ACT/365F",
    "model": {"name": "black_scholes", "volatility": 0.20},
    "method": {"name": "closed_form"},
    "rates": {"type": "flat", "rate": 0.05},
    "what_if": {
        "spot_moves": [0.1, -0.1, 0.0],
        "volatility_moves": [0.0, 0.05],
        "dates": 5,
        "chart_range": 0.5,
    },
}


def _leg(side: str, kind: str, strike: float, days: int = 365, **more: object) -> dict[str, object]:
    return {
        "side": side, "quantity": 1, "type": kind, "strike": {"as": "price", "value": strike},
        "expiry": {"as": "days", "days": days}, **more,
    }  # fmt: skip


COLLAR = [_leg("buy", "put", 90), _leg("sell", "call", 110)]
BULL = [_leg("buy", "call", 100), _leg("sell", "call", 110)]
STRADDLE = [_leg("buy", "call", 100), _leg("buy", "put", 100)]
BUTTERFLY = [_leg("buy", "call", 90), _leg("sell", "call", 100, quantity=2),
             _leg("buy", "call", 110)]  # fmt: skip
CALENDAR = [_leg("sell", "call", 100), _leg("buy", "call", 100, 730)]


def _parse(legs: list[dict[str, object]], **changes: object) -> _options_lab.Lab:
    parameters = copy.deepcopy(BASE) | {"legs": legs} | changes
    assert KIND.schema is not None
    check_parameters(KIND.schema, parameters)
    return _options_lab.parse(parameters)


def _all_pass(lab: _options_lab.Lab) -> dict[str, int]:
    """Assert that every check passes, and count them by name."""
    counts: dict[str, int] = {}
    for row in options_lab.check_rows(lab):
        assert row["passed"] is True, row
        counts[str(row["check"])] = counts.get(str(row["check"]), 0) + 1
    return counts


# ------------------------------------------------------------------------------ hand examples
@pytest.mark.parametrize(
    ("legs", "held", "cost", "gain", "loss", "roots"),
    [
        (COLLAR, 1, 96.2700, 13.7300, -6.2700, [96.2700]),
        (BULL, 0, 4.4105, 5.5895, -4.4105, [104.4105]),
        (STRADDLE, 0, 16.0241, math.inf, -16.0241, [83.9759, 116.0241]),
        (BUTTERFLY, 0, 1.8384, 8.1616, -1.8384, [91.8384, 108.1616]),
    ],
    ids=["collar", "bull", "straddle", "butterfly"],
)
def test_the_notes_hand_examples(
    legs: list[dict[str, object]], held: float, cost: float, gain: float, loss: float,
    roots: list[float],
) -> None:  # fmt: skip
    lab = _parse(legs, units_held=held)
    row = _options_lab.summary_table(lab).loc["before_fees"]
    assert row["cost"] == pytest.approx(cost, abs=1e-4)
    assert row["max_gain"] == pytest.approx(gain, abs=1e-4)
    assert row["max_loss"] == pytest.approx(loss, abs=1e-4)
    assert row["exact"]
    assert (row["horizon"], row["days"]) == ("2027-01-01", 365)
    spots = _options_lab.break_evens_table(lab).query("basis == 'before_fees'")
    assert list(spots["spot"]) == pytest.approx(roots, abs=1e-4)
    assert list(spots["move"]) == pytest.approx([r / 100 - 1 for r in roots], abs=1e-6)
    _all_pass(lab)


def test_the_calendar_is_searched() -> None:
    lab = _parse(CALENDAR)
    row = _options_lab.summary_table(lab).loc["before_fees"]
    assert row["max_gain"] == pytest.approx(4.7744, abs=1e-4)
    assert (row["max_gain_spot"], row["max_loss_spot"]) == (100.0, 0.0)
    assert not row["exact"]
    assert _all_pass(lab)["break-even"] == 2


def test_fees_move_the_break_evens_by_hand() -> None:
    lab = _parse(STRADDLE, fee=0.5)
    table = _options_lab.break_evens_table(lab)
    after = table[table["basis"] == "after_fees"]
    assert list(after["spot"]) == pytest.approx([82.9759, 117.0241], abs=1e-4)
    assert list(table.index) == [
        "before_fees_1", "before_fees_2", "after_fees_1", "after_fees_2",
    ]  # fmt: skip
    summary = _options_lab.summary_table(lab)
    assert list(summary["fees"]) == [0.0, 1.0]
    assert summary.loc["after_fees", "max_loss"] == pytest.approx(-17.0241, abs=1e-4)
    profile = _options_lab.profile_table(lab)
    gap = profile["profit_at_horizon"] - profile["net_profit_at_horizon"]
    assert gap.to_numpy() == pytest.approx(1.0)


def test_two_options_of_a_hundred_units_by_hand() -> None:
    legs = [leg | {"quantity": 2} for leg in BULL]
    lab = _parse(legs, contract_size=100, fee=3)
    assert lab.cost == pytest.approx(882.10, abs=0.01)
    assert lab.fees == 12.0  # four options at 3
    one, many = (_options_lab.legs_table(x).loc["total"] for x in (_parse(BULL), lab))
    for name in ("cost", "delta", "gamma", "vega_per_point", "theta_per_day", "rho_per_point"):
        assert many[name] == pytest.approx(200 * one[name])


def test_the_dates_by_hand() -> None:
    lab = _parse(BULL)
    assert _options_lab.horizon_days(lab) == (0, 91, 182, 274, 365)
    short = _parse([leg | {"expiry": {"as": "days", "days": 2}} for leg in BULL])
    assert _options_lab.horizon_days(short) == (0, 1, 2)  # each day once


# ------------------------------------------------------------------------------ ways to say a leg
def test_a_strike_by_delta_and_by_percentage() -> None:
    put = _leg("buy", "put", 1) | {"strike": {"as": "delta", "value": 0.25}}
    call = _leg("sell", "call", 1) | {"strike": {"as": "delta", "value": 0.25}}
    third = _leg("buy", "call", 1) | {"strike": {"as": "percent", "value": 1.10}}
    lab = _parse([put, call, third])
    strikes = [leg.contract.strike for leg in lab.legs]
    assert strikes == pytest.approx([93.7163, 122.7400, 110.0], abs=1e-4)
    assert _all_pass(lab)["strike by delta"] == 2


def test_the_volatility_behind_a_price() -> None:
    priced = _leg("buy", "call", 100, volatility={"as": "price", "value": 10.450583572185565})
    lab = _parse([priced])
    assert lab.legs[0].volatility == pytest.approx(0.20, abs=1e-9)
    assert _all_pass(lab)["implied volatility"] == 1
    futures = _parse([_leg("buy", "put", 95, volatility={"as": "price", "value": 6.0})],
                     model={"name": "black76", "volatility": 0.2})  # fmt: skip
    assert _all_pass(futures)["implied volatility"] == 1


def test_a_date_and_the_same_number_of_days_are_the_same_leg() -> None:
    dated = _leg("buy", "call", 100) | {"expiry": {"as": "date", "date": date(2027, 1, 1)}}
    assert _parse([dated]).legs == _parse([_leg("buy", "call", 100)]).legs


def test_a_legs_own_volatility_moves_only_that_leg() -> None:
    own = [BULL[0], BULL[1] | {"volatility": {"as": "typed", "value": 0.3}}]
    table, plain = (_options_lab.legs_table(_parse(x)) for x in (own, BULL))
    assert number(table, "leg_1", "price") == number(plain, "leg_1", "price")
    assert number(table, "leg_2", "price") > number(plain, "leg_2", "price")


# ------------------------------------------------------------------------------ the tables
def test_the_legs_add_up_to_the_total() -> None:
    lab = _parse(COLLAR, units_held=2, contract_size=3)
    table = _options_lab.legs_table(lab)
    assert list(table.index) == ["leg_1", "leg_2", "underlying", "total"]
    parts = table.drop(index="total")
    assert table.loc["total", "cost"] == pytest.approx(lab.cost)
    assert table.loc["total", "delta"] == pytest.approx(parts["delta"].sum())
    assert table.loc["underlying", "cost"] == 200.0
    owed = _options_lab.legs_table(_parse(COLLAR, units_held=-2))
    assert tuple(owed.loc["underlying", ["side", "quantity", "cost"]]) == ("owe", 2.0, -200.0)


def test_the_grids_agree_with_the_profile_and_each_other() -> None:
    lab = _parse(CALENDAR)
    volatility, time = _options_lab.what_if_volatility(lab), _options_lab.what_if_time(lab)
    assert list(volatility.index) == [-0.1, 0.0, 0.1]  # sorted
    assert list(volatility.columns) == ["spot", "volatility_unchanged", "volatility_plus_5"]
    assert list(time.columns) == ["spot", *(f"after_{d}_days" for d in (0, 91, 182, 274, 365))]
    assert number(volatility, 0.0, "volatility_unchanged") == 0.0
    assert number(time, 0.0, "after_0_days") == 0.0
    assert list(volatility["volatility_unchanged"]) == list(time["after_0_days"])
    profile = _options_lab.profile_table(lab)
    assert number(profile, 100.0, "profit_at_horizon") == number(time, 0.0, "after_365_days")
    assert number(profile, 100.0, "profit_today") == 0.0
    longer = _leg("buy", "call", 100, 730) | {"volatility": {"as": "typed", "value": 0.25}}
    shorter = _leg("sell", "call", 100) | {"volatility": {"as": "typed", "value": 0.25}}
    moved = _parse([shorter, longer]).cost - lab.cost
    assert number(volatility, 0.0, "volatility_plus_5") == pytest.approx(moved)


def test_the_profile_has_the_strikes_and_todays_spot() -> None:
    lab = _parse([_leg("buy", "call", 103.7), _leg("buy", "put", 20)])
    spots = list(_options_lab.profile_table(lab).index)
    assert spots == sorted(set(spots))
    assert {100.0, 103.7} <= set(spots)
    assert 20 not in spots  # out of the chart
    assert (spots[0], spots[-1]) == (50.0, 150.0)


def test_one_expiry_agrees_with_option_pricings_position(tmp_path: Path) -> None:
    config = tmp_path / "old.toml"
    example = ROOT / "configs/experiments/example_option_pricing_position.toml"
    config.write_text(example.read_text(encoding="utf-8").replace("../../results", "."), "utf-8")
    out = run_experiment(config, kinds=KINDS, overwrite=False).output_dir
    old = pd.read_csv(out / "position_summary.csv", index_col="measure")["value"]
    legs = [_leg("buy", "put", 3800), _leg("sell", "call", 4600)]
    contracts = pd.read_csv(out / "prices.csv", index_col="contract")
    for leg, name in zip(legs, ("put_3800", "call_4600"), strict=True):
        leg["expiry"] = {
            "as": "date",
            "date": date.fromisoformat(str(contracts.loc[name, "expiry"])),
        }
    raw = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert raw["status"] == "success"
    lab = _parse(legs, spot=4200.0, units_held=1, valuation_date=date(2026, 1, 2),
                 model={"name": "black_scholes", "volatility": 0.18},
                 rates={"type": "flat", "rate": 0.025},
                 dividends={"type": "yield", "rate": _old_yield(config)})  # fmt: skip
    total = _options_lab.legs_table(lab).loc["total"]
    summary = _options_lab.summary_table(lab).loc["before_fees"]
    assert total["cost"] == pytest.approx(old["cost"], rel=1e-12)
    assert total["delta"] == pytest.approx(old["delta"], rel=1e-12)
    assert total["theta_per_day"] == pytest.approx(old["theta_per_day"], rel=1e-12)
    assert summary["max_gain"] == pytest.approx(old["max_gain"], rel=1e-12)
    assert summary["max_loss"] == pytest.approx(old["max_loss"], rel=1e-12)
    roots = _options_lab.break_evens_table(lab)["spot"]
    assert roots["before_fees_1"] == pytest.approx(old["break_even_1"], rel=1e-12)


def _old_yield(config: Path) -> float:
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    return float(raw["parameters"]["dividends"]["rate"])


# ------------------------------------------------------------------------------ models, methods
HESTON = {"name": "heston", "v0": 0.04, "kappa": 1.5, "theta": 0.05, "sigma": 0.4, "rho": -0.6}


def test_heston_is_checked_by_lewis_and_has_no_vega() -> None:
    lab = _parse(CALENDAR, model=HESTON)
    counts = _all_pass(lab)
    assert counts["heston"] == 1
    assert "vega" not in counts
    table = _options_lab.legs_table(lab)
    assert table[["vega_per_point", "volatility"]].isna().all(axis=None)
    assert "vega_per_point" not in _options_lab.profile_table(lab)
    assert math.isfinite(number(table, "total", "theta_per_day"))


@pytest.mark.parametrize("last", [365, 730])
def test_a_stretch_of_zero_is_one_line(last: int) -> None:
    lab = _parse([_leg("buy", "call", 100, last), _leg("sell", "call", 100, last),
                  _leg("buy", "put", 80), _leg("sell", "put", 80)])  # fmt: skip
    table = _options_lab.break_evens_table(lab)
    assert list(table.index) == ["before_fees_1", "after_fees_1"]
    assert list(table["spot"]) == [0.0, 0.0]
    assert list(table["until"]) == [math.inf, math.inf]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"contract_size": 0}, "contract_size"),
        ({"fee": -1.0}, "fee"),
        ({"model": "black_scholes"}, "model must be a table"),
        ({"model": {"name": "heston", "v0": 0.0, "kappa": 1.0, "theta": 0.04, "sigma": 0.3,
                    "rho": 0.0}}, "v0"),
        ({"method": {}}, "method must be a table"),
        ({"legs": []}, "at least one"),
        ({"legs": ["call"]}, "leg_1 must be a table"),
        ({"legs": [_leg("buy", "call", 100, quantity=0)]}, "quantity"),
        ({"legs": [_leg("buy", "call", 100, volatility={"as": "typed", "value": 0})]},
         "volatility must be above zero"),
        ({"legs": [_leg("buy", "call", 100) | {"strike": 100}]}, "strike must be a table"),
        ({"legs": [_leg("buy", "call", 100) | {"expiry": 90}]}, "expiry must be a table"),
        ({"what_if": BASE["what_if"] | {"spot_moves": [-1.0, 0.0]}}, "cannot lose"),
        ({"what_if": BASE["what_if"] | {"chart_range": 1.0}}, "chart_range"),
    ],
)  # fmt: skip
def test_the_reader_refuses_what_the_schema_would_stop(
    changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _options_lab.parse(copy.deepcopy(BASE) | {"legs": COLLAR} | changes)


def test_the_notice_names_the_method_the_dividends_and_the_failed_checks() -> None:
    method = {"name": "crank_nicolson", "spot_steps": 50, "time_steps": 40}
    paid = {"type": "cash", "payments": [{"date": date(2026, 6, 1), "amount": 1.0}]}
    text = options_lab._notice(_parse(BULL, method=method, dividends=paid), 2)
    assert "Valued by crank-nicolson with 50 price and 40 time steps." in text
    assert "escrowed model" in text
    assert "2 checks failed" in text
    assert "No fees are counted." in text
    tree = _parse(BULL, method={"name": "binomial", "steps": 50}, fee=1.0)
    assert "Valued by binomial with 50 steps." in options_lab._notice(tree, 0)
    assert "No fees" not in options_lab._notice(tree, 0)


def test_futures_prices() -> None:
    lab = _parse(STRADDLE, model={"name": "black76", "volatility": 0.2})
    assert lab.cost == pytest.approx(2 * 7.5771, abs=1e-3)  # e^-0.05 x 100 x (2 N(0.1) - 1) x 2
    _all_pass(lab)


@pytest.mark.parametrize(
    "method",
    [
        {"name": "binomial", "steps": 60},
        {"name": "trinomial", "steps": 60},
        {"name": "crank_nicolson", "spot_steps": 60, "time_steps": 40},
    ],
    ids=lambda m: str(m["name"]),
)
def test_american_legs_on_every_method(method: dict[str, object]) -> None:
    legs = [_leg("buy", "put", 105, 200, style="american"), _leg("sell", "put", 95, 100)]
    lab = _parse(legs, method=method)
    european = _parse([leg | {"style": "european"} for leg in legs], method=method)
    assert lab.cost > european.cost
    counts = _all_pass(lab)
    assert counts["early exercise"] == counts["other method"] == counts["closed form"] == 1
    profile = _options_lab.profile_table(lab)
    assert "gamma" in profile
    assert "theta_per_day" not in profile  # a tree's charts do without its bumps
    assert number(_options_lab.summary_table(lab), "before_fees", "max_gain") < math.inf


def test_curves_and_dividends_pass_the_checks() -> None:
    curve = {"type": "curve", "maturities": [0.25, 1.0, 3.0], "rates": [0.02, 0.03, 0.035],
             "below_first": "flat"}  # fmt: skip
    cash = {"type": "cash", "payments": [{"date": date(2026, 6, 1), "amount": 2.0},
                                         {"date": date(2027, 6, 1), "amount": 2.0}]}  # fmt: skip
    _all_pass(_parse(CALENDAR, rates=curve, dividends=cash, units_held=1))
    _all_pass(_parse(CALENDAR, rates=curve, dividends={"type": "yield", "rate": 0.03}))


@pytest.mark.parametrize("volatility", [0.02, 0.2, 1.5])
@pytest.mark.parametrize("days", [1, 7, 365, 3650])
def test_the_checks_hold_from_a_day_to_ten_years(days: int, volatility: float) -> None:
    legs = [_leg("buy", "call", 101, days), _leg("sell", "put", 97, 2 * days)]
    _all_pass(_parse(legs, model={"name": "black_scholes", "volatility": volatility}))


# ------------------------------------------------------------------------------ refusals
NUMERICAL = {"name": "binomial", "steps": 50}


@pytest.mark.parametrize(
    ("legs", "changes", "message"),
    [
        ([_leg("buy", "put", 100, style="american")], {}, "leg_1: American exercise needs"),
        ([_leg("buy", "put", 100) | {"strike": {"as": "delta", "value": 0.3}}],
         {"model": HESTON}, "strike by delta"),
        ([_leg("buy", "put", 100, volatility={"as": "typed", "value": 0.3})], {"model": HESTON},
         "no volatility of its own"),
        ([_leg("buy", "put", 1, volatility={"as": "price", "value": 3.0})
          | {"strike": {"as": "delta", "value": 0.3}}], {}, "needs a strike given"),
        ([_leg("buy", "put", 100, style="american", volatility={"as": "price", "value": 6.0})],
         {"method": NUMERICAL}, "european option only"),
        ([_leg("buy", "call", 100, volatility={"as": "price", "value": 100.5})], {}, "leg_1"),
        (BULL, {"model": {"name": "black76", "volatility": 0.2}, "units_held": 1}, "cannot hold"),
        (BULL, {"model": {"name": "black76", "volatility": 0.2},
                "dividends": {"type": "yield", "rate": 0.01}}, "carries no dividends"),
        (BULL, {"model": HESTON, "method": NUMERICAL}, "black_scholes only"),
        (BULL, {"model": HESTON, "dividends": {"type": "cash", "payments": [
            {"date": date(2026, 6, 1), "amount": 1.0}]}}, "cash dividends"),
        (BULL, {"model": HESTON, "simulation": {"paths": 1024, "antithetic": False}},
         "not heston"),
        ([_leg("buy", "put", 100, style="american")],
         {"method": NUMERICAL, "simulation": {"paths": 1024, "antithetic": False}},
         "european options only"),
        (BULL, {"simulation": {"paths": 1025, "antithetic": True}}, "even number"),
        (BULL, {"what_if": BASE["what_if"] | {"volatility_moves": [-0.2]}}, "no volatility"),
        (BULL, {"what_if": BASE["what_if"] | {"spot_moves": [0.1, 0.1]}}, "different numbers"),
        ([_leg("buy", "call", 100) | {"expiry": {"as": "date", "date": date(2026, 1, 1)}}], {},
         "must be after"),
        ([_leg("buy", "call", 100)] * 13, {}, "at most 12"),
        (CALENDAR, {"rates": {"type": "curve", "maturities": [1.0, 3.0], "rates": [0.02, 0.03],
                              "below_first": "refuse"},
                    "what_if": BASE["what_if"] | {"dates": 4}}, "below|before|shorter|first"),
    ],
)  # fmt: skip
def test_what_cannot_be_valued_is_refused_before_the_run(
    legs: list[dict[str, object]], changes: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _parse(legs, **changes)


# ------------------------------------------------------------------------------ the run
def test_the_example_runs_and_every_check_passes(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    text = EXAMPLE.read_text(encoding="utf-8").replace("../../results", ".")
    config.write_text(text, encoding="utf-8")
    assert main(["run", str(config)]) == 0
    out = next(tmp_path.glob("example-options-lab/**/record.json")).parent
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert record["scalars"]["checks_failed"]["value"] == 0.0
    assert record["scalars"]["checks_passed"]["value"] == 10.0
    simulation = pd.read_csv(out / "simulation.csv").iloc[0]
    assert simulation["lower"] < simulation["value"] < simulation["upper"]
    assert simulation["reference"] == pytest.approx(record["scalars"]["cost"]["value"])
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "2027-04-16, the first expiry" in notice
    assert "searched, not exact" in notice


def test_a_simulation_needs_a_seed(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    text = EXAMPLE.read_text(encoding="utf-8").replace("seed = 20261217\n", "")
    config.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError, match="seed"):
        run_experiment(config, kinds=KINDS, overwrite=False)


class _Wrong(ClosedForm):
    """Black-Scholes with a value and a delta a thousandth too large."""

    def measures(self, contract: OptionContract, market: Market) -> Measures:
        m = super().measures(contract, market)
        return replace(m, delta=m.delta * 1.001, price=m.price * 1.001)


def test_a_wrong_number_fails_its_check() -> None:
    lab = replace(_parse(BULL), pricing=_Wrong(futures=False))
    failed = {row["check"] for row in options_lab.check_rows(lab) if row["passed"] is False}
    assert {"parity", "theta"} <= failed
    with_delta = [_leg("buy", "call", 1) | {"strike": {"as": "delta", "value": 0.3}}]
    right = _parse(with_delta)
    moved = replace(right, legs=(replace(right.legs[0], delta=0.31),))
    failed = {row["check"] for row in options_lab.check_rows(moved) if row["passed"] is False}
    assert failed == {"strike by delta"}
